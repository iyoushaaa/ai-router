import os
import json
import urllib.request
import pytest
from router import ModelConfig, ModelRegistry, AIRouter, RateLimitError


def test_registry_loading(tmp_path):
    # Test loading from sample models.json or default fallback
    registry = ModelRegistry("models.json")
    assert len(registry.models) >= 3

    # Check specialty matching
    coders = registry.find_by_specialty("coder")
    assert len(coders) > 0
    assert "coder" in [s.lower() for s in coders[0].specialties]


def test_model_matching_fallback():
    registry = ModelRegistry("models.json")
    # Search for non-existent specialty should return all models as fallback
    matches = registry.find_by_specialty("nonexistent-specialty")
    assert len(matches) == len(registry.models)


def test_demo_mode_planning():
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=True)
    subtasks = router.plan_goal("Create a test application")
    assert isinstance(subtasks, list)
    assert len(subtasks) >= 2
    assert "assigned_specialty" in subtasks[0]


def test_rate_limit_fallback(monkeypatch):
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=True)

    call_count = {}

    def mock_call_model(self, model, prompt):
        call_count[model.id] = call_count.get(model.id, 0) + 1
        # First model raises RateLimitError
        if call_count[model.id] == 1 and model.id == "coder-groq":
            raise RateLimitError("Rate limit 429")
        return f"Success from {model.id}"

    monkeypatch.setattr(AIRouter, "call_model", mock_call_model)

    res = router.execute_with_fallback("coder", "Test prompt")
    assert res["success"] is True
    # Should have fallen back from coder-groq to another model (e.g., reviewer-openrouter or planner-gemini)
    assert res["model_id"] != "coder-groq" or len(call_count.get("coder-groq", 0)) > 1


def test_planner_json_parsing():
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=False)

    # Mock call_model for planner to return clean json
    json_response = '''[
        {"id": 1, "title": "Task 1", "description": "Desc 1", "assigned_specialty": "coder"},
        {"id": 2, "title": "Task 2", "description": "Desc 2", "assigned_specialty": "reviewer"}
    ]'''

    monkeypatch_obj = AIRouter
    # We can test plan_goal by mocking call_model
    class MockRouter(AIRouter):
        def call_model(self, model, prompt):
            return json_response

    mock_router = MockRouter(registry, demo_mode=False)
    subtasks = mock_router.plan_goal("Build something")
    assert len(subtasks) == 2
    assert subtasks[0]["title"] == "Task 1"
    assert subtasks[1]["assigned_specialty"] == "reviewer"


def test_user_agent_header(tmp_path, monkeypatch):
    registry = ModelRegistry("models.json")
    cache_file = str(tmp_path / "test_cache.db")
    router = AIRouter(registry, demo_mode=False, cache_path=cache_file)

    captured_requests = []

    class MockResponse:
        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": "User-Agent test response"}}]
            }).encode("utf-8")
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

    def mock_urlopen(req, timeout=30):
        captured_requests.append(req)
        return MockResponse()

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")

    model = registry.models[0]
    res = router.call_model(model, "test prompt")
    assert res == "User-Agent test response"
    assert len(captured_requests) == 1
    req = captured_requests[0]
    user_agent = req.headers.get("User-agent") or req.get_header("User-agent")
    assert user_agent == "ai-router/1.0"


def test_skip_unset_api_key_models(monkeypatch):
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=False)

    # Set GEMINI_API_KEY, but ensure GROQ_API_KEY and OPENROUTER_API_KEY are unset
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    attempted_models = []

    def mock_call_model(self, model, prompt):
        attempted_models.append(model.id)
        if model.api_key_env == "GEMINI_API_KEY":
            return "Gemini success"
        raise ValueError(f"Should not be called for {model.id}")

    monkeypatch.setattr(AIRouter, "call_model", mock_call_model)

    res = router.execute_with_fallback("coder", "Write code")
    assert res["success"] is True
    assert "coder-groq" not in attempted_models
    assert res["model_id"] in ["planner-gemini", "writer-gemini"]


def test_context_chaining(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=False)

    prompts_received = []

    def mock_plan_goal(self, goal):
        return [
            {"id": 1, "title": "Coder Task", "description": "Write code", "assigned_specialty": "coder"},
            {"id": 2, "title": "Reviewer Task", "description": "Review code", "assigned_specialty": "reviewer"}
        ]

    def mock_call_model(self, model, prompt):
        prompts_received.append(prompt)
        if "Coder Task" in prompt:
            return "Here is the implemented code: print('hello')"
        else:
            return "Review passed"

    monkeypatch.setattr(AIRouter, "plan_goal", mock_plan_goal)
    monkeypatch.setattr(AIRouter, "call_model", mock_call_model)

    router.run("Test goal")

    assert len(prompts_received) == 2
    # Second prompt should contain output from the first subtask
    assert "Here is the implemented code: print('hello')" in prompts_received[1]


def test_empty_response_fallback(monkeypatch):
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=True)

    monkeypatch.setenv("SIMULATE_EMPTY_RESPONSE", "1")

    res = router.execute_with_fallback("planner", "Test prompt for empty response")
    assert res["success"] is True
    assert res["model_id"] != "planner-nemotron-ultra"
    assert "DEMO RESULT" in res["output"]


def test_response_cache_hit(tmp_path, monkeypatch):
    registry = ModelRegistry("models.json")
    cache_file = str(tmp_path / "test_cache.db")
    router = AIRouter(registry, demo_mode=False, cache_path=cache_file, no_cache=False)

    call_count = 0

    class MockResponse:
        def read(self):
            nonlocal call_count
            call_count += 1
            return json.dumps({
                "choices": [{"message": {"content": f"API response {call_count}"}}]
            }).encode("utf-8")
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

    def mock_urlopen(req, timeout=30):
        return MockResponse()

    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    model = registry.models[0]
    prompt = "Hello cache"

    # First call: hits API
    res1 = router.call_model(model, prompt)
    assert res1 == "API response 1"
    assert call_count == 1

    # Second call: cache hit, should not increment call_count
    res2 = router.call_model(model, prompt)
    assert res2 == "API response 1"
    assert call_count == 1


def test_no_cache_flag(tmp_path, monkeypatch):
    registry = ModelRegistry("models.json")
    cache_file = str(tmp_path / "test_cache.db")
    router = AIRouter(registry, demo_mode=False, cache_path=cache_file, no_cache=True)

    call_count = 0

    class MockResponse:
        def read(self):
            nonlocal call_count
            call_count += 1
            return json.dumps({
                "choices": [{"message": {"content": f"API response {call_count}"}}]
            }).encode("utf-8")
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

    def mock_urlopen(req, timeout=30):
        return MockResponse()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    model = registry.models[0]
    prompt = "Hello no cache"

    # First call
    res1 = router.call_model(model, prompt)
    assert res1 == "API response 1"
    assert call_count == 1

    # Second call with no_cache=True: should hit API again
    res2 = router.call_model(model, prompt)
    assert res2 == "API response 2"
    assert call_count == 2


def test_subtask_stats_tracking():
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=True)
    res = router.execute_with_fallback("coder", "Test prompt for stats")
    assert res["success"] is True
    assert "model_id" in res
    assert "cache_hit" in res
    assert "fallback_used" in res

    report = router.run("Test goal for stats", output_file=None)
    assert report["subtasks_count"] > 0
    for r in report["results"]:
        exec_info = r["execution"]
        assert "elapsed_seconds" in exec_info
        assert "cache_hit" in exec_info
        assert "fallback_used" in exec_info


def test_health_check_demo_mode():
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=True)
    results = router.health_check()
    assert isinstance(results, list)
    assert len(results) == len(registry.models)
    for r in results:
        assert r["status"] == "OK"
        assert r["latency"] is not None


def test_health_check_no_key(monkeypatch):
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=False)
    for m in registry.models:
        if m.api_key_env:
            monkeypatch.delenv(m.api_key_env, raising=False)

    results = router.health_check()
    assert len(results) == len(registry.models)
    for r in results:
        assert r["status"] == "NO_KEY"
        assert r["latency"] is None


def test_health_check_statuses(monkeypatch):
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=False)

    for m in registry.models:
        if m.api_key_env:
            monkeypatch.setenv(m.api_key_env, "test-key")

    def mock_call_model(self, model, prompt, timeout=30, bypass_cache=False):
        if model.id == "planner-gemini":
            return "OK"
        elif model.id == "coder-groq":
            raise RateLimitError("Rate limit 429")
        else:
            raise RuntimeError("Connection error")

    monkeypatch.setattr(AIRouter, "call_model", mock_call_model)

    results = router.health_check()
    status_map = {r["model_id"]: r["status"] for r in results}
    assert status_map.get("planner-gemini") == "OK"
    assert status_map.get("coder-groq") == "RATE_LIMITED"
    assert status_map.get("reviewer-gemma4-31b") == "ERROR"


def test_priority_sorting():
    registry = ModelRegistry("models.json")
    coders = registry.find_by_specialty("coder")
    priorities = [m.priority for m in coders if "coder" in [s.lower() for s in m.specialties]]
    assert priorities == sorted(priorities, reverse=True)


def test_failure_demotion(tmp_path):
    registry = ModelRegistry("models.json")
    cache_file = str(tmp_path / "test_demotion.db")
    router = AIRouter(registry, demo_mode=True, cache_path=cache_file)
    
    candidates = router.registry.find_by_specialty("coder")
    top_model = candidates[0]
    
    for _ in range(5):
        router._record_failure(top_model.id)
        
    ranked = router._rank_candidates(candidates, "coder")
    assert ranked[0].id != top_model.id


def test_workspace_file_reading(tmp_path):
    from router import read_workspace_files
    (tmp_path / "hello.txt").write_text("hello workspace", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "code.py").write_text("print('sub')", encoding="utf-8")

    files = read_workspace_files(str(tmp_path))
    assert files["hello.txt"] == "hello workspace"
    assert files["sub/code.py"] == "print('sub')"


def test_path_traversal_blocking(tmp_path):
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=True)

    # Valid path inside workspace
    valid = router.safe_path(str(tmp_path), "safe.txt")
    assert valid.startswith(str(tmp_path))

    # Path traversal attempts should raise ValueError
    import pytest
    with pytest.raises(ValueError, match="Path traversal blocked"):
        router.safe_path(str(tmp_path), "../outside.txt")

    with pytest.raises(ValueError, match="Path traversal blocked"):
        router.safe_path(str(tmp_path), "/etc/passwd")


def test_workspace_file_writing_and_diff(tmp_path):
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=True)

    res = router.run_workspace(str(tmp_path), "Create test files", auto_approve=True)
    assert res["success"] is True
    assert (tmp_path / "solution.py").exists()
    assert (tmp_path / "test_solution.py").exists()


def test_workspace_auto_repair_on_failure(tmp_path, monkeypatch):
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=False)

    call_attempts = []

    def mock_execute_with_fallback(self, specialty, prompt):
        call_attempts.append(prompt)
        if len(call_attempts) == 1:
            return {
                "success": True,
                "model_id": "coder-default",
                "output": json.dumps([
                    {"path": "bad.py", "content": "def broken_syntax(\n"}
                ])
            }
        else:
            return {
                "success": True,
                "model_id": "coder-default",
                "output": json.dumps([
                    {"path": "bad.py", "content": "def working():\n    return True\n"}
                ])
            }

    monkeypatch.setattr(AIRouter, "execute_with_fallback", mock_execute_with_fallback)

    res = router.run_workspace(str(tmp_path), "Fix code", auto_approve=True)
    assert res["success"] is True
    assert len(call_attempts) == 2
    assert "py_compile error" in call_attempts[1] or "syntax" in call_attempts[1].lower()


def test_workspace_interactive_prompt_rejection(tmp_path, monkeypatch):
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=True)

    monkeypatch.setattr("builtins.input", lambda prompt_str: "n")
    res = router.run_workspace(str(tmp_path), "Test rejection", auto_approve=False)
    assert not (tmp_path / "solution.py").exists()


def test_workspace_interactive_prompt_approval(tmp_path, monkeypatch):
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=True)

    monkeypatch.setattr("builtins.input", lambda prompt_str: "y")
    res = router.run_workspace(str(tmp_path), "Test approval", auto_approve=False)
    assert (tmp_path / "solution.py").exists()


def test_redteam_provider_selection(monkeypatch):
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=False)

    # Set up environment so multiple providers are "available"
    monkeypatch.setenv("GEMINI_API_KEY", "key1")
    monkeypatch.setenv("GROQ_API_KEY", "key2")
    monkeypatch.setenv("OPENROUTER_API_KEY", "key3")

    # If coder is from OpenRouter
    reviewer = router._select_redteam_reviewer("coder-particle1") # Particle1 is OpenRouter
    assert reviewer is not None
    # Reviewer should NOT be from OpenRouter if possible
    from router import get_provider
    assert get_provider(reviewer) != "openrouter"

    # If coder is from Gemini
    reviewer = router._select_redteam_reviewer("planner-gemini")
    assert reviewer is not None
    assert get_provider(reviewer) != "gemini"


def test_redteam_catch_and_patch(tmp_path, monkeypatch):
    registry = ModelRegistry("models.json")
    router = AIRouter(registry, demo_mode=False)

    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setenv("GROQ_API_KEY", "key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "key")

    call_counts = {"coder": 0, "reviewer": 0}

    def mock_call_model(self, model, prompt, **kwargs):
        if "Security Reviewer" in prompt:
            call_counts["reviewer"] += 1
            return json.dumps({"path": "test_redteam.py", "content": "def test_fail(): assert False"})
        else:
            call_counts["coder"] += 1
            if call_counts["coder"] == 1:
                return json.dumps([{"path": "foo.py", "content": "def foo(): return 1"}])
            else:
                # Repair round
                return json.dumps([{"path": "foo.py", "content": "def foo(): return 2"}])

    monkeypatch.setattr(AIRouter, "call_model", mock_call_model)

    # We need to mock validate_workspace to return True for the first coder attempt
    # so redteam is triggered.
    import router as router_mod
    def mock_validate(workspace_dir):
        return True, ""
    
    monkeypatch.setattr(router_mod, "validate_workspace", mock_validate)

    # Run workspace with redteam enabled
    res = router.run_workspace(str(tmp_path), "Test redteam", auto_approve=True, redteam=True)
    
    assert res["success"] is True
    assert call_counts["reviewer"] == 1
    assert call_counts["coder"] == 2 # Initial + Repair






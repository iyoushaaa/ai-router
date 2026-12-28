#!/usr/bin/env python3
"""Zero-dependency Python 3 multi-model AI router.

Supports registry loading (models.json), task decomposition by a planner model,
model matching by specialty tags, automatic 429/rate-limit fallback execution,
and a fully offline --demo mode.
"""

import argparse
import dataclasses
import difflib
import hashlib
import json
import os
import shutil
import py_compile
import sqlite3
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


def read_workspace_files(workspace_dir: str) -> Dict[str, str]:
    files = {}
    base = os.path.abspath(workspace_dir)
    ignore_dirs = {".git", ".pytest_cache", "__pycache__", "node_modules", ".venv", "venv"}
    for root, dirs, filenames in os.walk(base):
        dirs[:] = [d for d in dirs if d not in ignore_dirs and not d.startswith(".")]
        for filename in filenames:
            if filename.startswith("."):
                continue
            abs_path = os.path.join(root, filename)
            rel_path = os.path.relpath(abs_path, base)
            try:
                with open(abs_path, "r", encoding="utf-8") as f:
                    content = f.read()
                files[rel_path] = content
            except Exception:
                pass
    return files


def show_diff(old_content: str, new_content: str, filepath: str) -> str:
    old_lines = old_content.splitlines(keepends=True)
    new_lines = new_content.splitlines(keepends=True)
    diff = list(difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=f"a/{filepath}",
        tofile=f"b/{filepath}"
    ))
    return "".join(diff)


def prompt_user_approval(filepath: str, diff_str: str) -> bool:
    print(f"\n--- Proposed Diff for {filepath} ---")
    print(diff_str if diff_str else "(New file or no changes)")
    try:
        choice = input(f"Apply changes to {filepath}? [y/N]: ").strip().lower()
        return choice in ("y", "yes")
    except EOFError:
        return False


def validate_workspace(workspace_dir: str) -> tuple[bool, str]:
    error_msgs = []
    base = os.path.abspath(workspace_dir)
    
    # 1. py_compile on .py files
    for root, dirs, filenames in os.walk(base):
        dirs[:] = [d for d in dirs if d not in {".git", ".pytest_cache", "__pycache__", "node_modules", ".venv", "venv"}]
        for filename in filenames:
            if filename.endswith(".py"):
                py_path = os.path.join(root, filename)
                try:
                    py_compile.compile(py_path, doraise=True)
                except Exception as e:
                    rel = os.path.relpath(py_path, base)
                    error_msgs.append(f"py_compile error in {rel}:\n{e}")

    # 1b. node --check on .js files if node is installed
    if shutil.which("node"):
        for root, dirs, filenames in os.walk(base):
            dirs[:] = [d for d in dirs if d not in {".git", ".pytest_cache", "__pycache__", "node_modules", ".venv", "venv"}]
            for filename in filenames:
                if filename.endswith(".js") and not filename.startswith("."):
                    js_path = os.path.join(root, filename)
                    try:
                        res = subprocess.run(
                            ["node", "--check", js_path],
                            cwd=base,
                            capture_output=True,
                            text=True,
                            timeout=30
                        )
                        if res.returncode != 0:
                            rel = os.path.relpath(js_path, base)
                            error_msgs.append(f"node --check error in {rel}:\nStdout:\n{res.stdout}\nStderr:\n{res.stderr}")
                    except Exception as e:
                        rel = os.path.relpath(js_path, base)
                        error_msgs.append(f"Failed to run node --check on {rel}: {e}")

    # 2. pytest if test_*.py files exist
    has_tests = False
    for root, dirs, filenames in os.walk(base):
        dirs[:] = [d for d in dirs if d not in {".git", ".pytest_cache", "__pycache__", "node_modules", ".venv", "venv"}]
        for filename in filenames:
            if filename.startswith("test_") and filename.endswith(".py"):
                has_tests = True
                break
        if has_tests:
            break

    if has_tests:
        try:
            res = subprocess.run(
                [sys.executable, "-m", "pytest", "-v"],
                cwd=base,
                capture_output=True,
                text=True,
                timeout=60
            )
            if res.returncode != 0:
                error_msgs.append(f"pytest failed (exit code {res.returncode}):\nStdout:\n{res.stdout}\nStderr:\n{res.stderr}")
        except Exception as e:
            error_msgs.append(f"Failed to run pytest: {e}")

    if error_msgs:
        return False, "\n\n".join(error_msgs)
    return True, ""


@dataclasses.dataclass
class ModelConfig:
    id: str
    base_url: str
    model_name: str
    api_key_env: str
    specialties: List[str]
    priority: int = 50


def get_provider(model: ModelConfig) -> str:
    if model.api_key_env:
        base = model.api_key_env.replace("_API_KEY", "").replace("_KEY", "").lower()
        if base:
            return base
    if "groq.com" in model.base_url:
        return "groq"
    if "googleapis.com" in model.base_url:
        return "gemini"
    if "openrouter.ai" in model.base_url:
        return "openrouter"
    return "custom"


class ModelRegistry:
    def __init__(self, registry_path: str = "models.json"):
        self.models: List[ModelConfig] = []
        self.load(registry_path)

    def load(self, path: str):
        if not os.path.exists(path):
            # Fallback default models if registry file missing
            self.models = [
                ModelConfig(
                    id="planner-default",
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                    model_name="gemini-2.5-flash",
                    api_key_env="GEMINI_API_KEY",
                    specialties=["planner", "general"],
                    priority=90
                ),
                ModelConfig(
                    id="coder-default",
                    base_url="https://api.groq.com/openai/v1",
                    model_name="llama-3.3-70b-versatile",
                    api_key_env="GROQ_API_KEY",
                    specialties=["coder", "implementation"],
                    priority=85
                ),
                ModelConfig(
                    id="reviewer-default",
                    base_url="https://openrouter.ai/api/v1",
                    model_name="deepseek/deepseek-chat",
                    api_key_env="OPENROUTER_API_KEY",
                    specialties=["reviewer", "security"],
                    priority=80
                )
            ]
            return

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            for m in data.get("models", []):
                self.models.append(
                    ModelConfig(
                        id=m.get("id", "unknown"),
                        base_url=m.get("base_url", ""),
                        model_name=m.get("model_name", ""),
                        api_key_env=m.get("api_key_env", ""),
                        specialties=m.get("specialties", []),
                        priority=m.get("priority", 50) if m.get("priority") is not None else 50
                    )
                )

    def find_by_specialty(self, specialty: str) -> List[ModelConfig]:
        """Return models matching specialty, sorted by relevance (exact match first) and priority."""
        matches = []
        others = []
        for model in self.models:
            if specialty.lower() in [s.lower() for s in model.specialties]:
                matches.append(model)
            else:
                others.append(model)
        matches.sort(key=lambda m: m.priority, reverse=True)
        others.sort(key=lambda m: m.priority, reverse=True)
        return matches + others


class RateLimitError(Exception):
    """Raised when an API returns 429 Rate Limit."""
    pass


class AIRouter:
    def __init__(self, registry: ModelRegistry, demo_mode: bool = False, verbose: bool = False, no_cache: bool = False, cache_path: str = "cache.db"):
        self.registry = registry
        self.demo_mode = demo_mode
        self.verbose = verbose
        self.no_cache = no_cache
        self.cache_path = cache_path
        if not self.no_cache:
            self._init_cache()

    def log(self, msg: str):
        if self.verbose or self.demo_mode:
            print(f"[AIRouter] {msg}")

    def _init_cache(self):
        try:
            conn = sqlite3.connect(self.cache_path)
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS response_cache (
                    hash TEXT PRIMARY KEY,
                    response TEXT
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS model_stats (
                    model_id TEXT PRIMARY KEY,
                    successes INTEGER DEFAULT 0,
                    failures INTEGER DEFAULT 0
                )
                """
            )
            conn.commit()
            conn.close()
        except Exception as e:
            self.log(f"Failed to initialize cache database: {e}")

    def _ensure_stats_table(self):
        try:
            conn = sqlite3.connect(self.cache_path)
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS model_stats (
                    model_id TEXT PRIMARY KEY,
                    successes INTEGER DEFAULT 0,
                    failures INTEGER DEFAULT 0
                )
                """
            )
            conn.commit()
            conn.close()
        except Exception as e:
            self.log(f"Failed to ensure model_stats table: {e}")

    def _get_model_stats(self, model_id: str) -> tuple:
        self._ensure_stats_table()
        try:
            conn = sqlite3.connect(self.cache_path)
            cursor = conn.cursor()
            cursor.execute("SELECT successes, failures FROM model_stats WHERE model_id = ?", (model_id,))
            row = cursor.fetchone()
            conn.close()
            if row:
                return (row[0] or 0, row[1] or 0)
        except Exception as e:
            self.log(f"Model stats read error: {e}")
        return (0, 0)

    def _record_success(self, model_id: str):
        self._ensure_stats_table()
        try:
            conn = sqlite3.connect(self.cache_path)
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO model_stats (model_id, successes, failures)
                VALUES (?, 1, 0)
                ON CONFLICT(model_id) DO UPDATE SET successes = successes + 1
                """,
                (model_id,)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            self.log(f"Model stats success record error: {e}")

    def _record_failure(self, model_id: str):
        self._ensure_stats_table()
        try:
            conn = sqlite3.connect(self.cache_path)
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO model_stats (model_id, successes, failures)
                VALUES (?, 0, 1)
                ON CONFLICT(model_id) DO UPDATE SET failures = failures + 1
                """,
                (model_id,)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            self.log(f"Model stats failure record error: {e}")

    def _calculate_effective_score(self, model: ModelConfig) -> int:
        successes, failures = self._get_model_stats(model.id)
        return model.priority + (successes * 5) - (failures * 15)

    def _rank_candidates(self, candidates: List[ModelConfig], specialty: Optional[str] = None) -> List[ModelConfig]:
        if not specialty:
            return sorted(candidates, key=lambda m: self._calculate_effective_score(m), reverse=True)
        
        matches = [m for m in candidates if specialty.lower() in [s.lower() for s in m.specialties]]
        others = [m for m in candidates if specialty.lower() not in [s.lower() for s in m.specialties]]
        
        matches.sort(key=lambda m: self._calculate_effective_score(m), reverse=True)
        others.sort(key=lambda m: self._calculate_effective_score(m), reverse=True)
        return matches + others

    def _get_cache_key(self, model_name: str, prompt: str) -> str:
        hasher = hashlib.sha256()
        hasher.update(model_name.encode("utf-8"))
        hasher.update(b"\n")
        hasher.update(prompt.encode("utf-8"))
        return hasher.hexdigest()

    def _get_cached_response(self, cache_key: str) -> Optional[str]:
        if self.no_cache:
            return None
        try:
            conn = sqlite3.connect(self.cache_path)
            cursor = conn.cursor()
            cursor.execute("SELECT response FROM response_cache WHERE hash = ?", (cache_key,))
            row = cursor.fetchone()
            conn.close()
            if row:
                return row[0]
        except Exception as e:
            self.log(f"Cache read error: {e}")
        return None

    def _set_cached_response(self, cache_key: str, response: str):
        if self.no_cache:
            return
        try:
            conn = sqlite3.connect(self.cache_path)
            cursor = conn.cursor()
            cursor.execute(
                "INSERT OR REPLACE INTO response_cache (hash, response) VALUES (?, ?)",
                (cache_key, response)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            self.log(f"Cache write error: {e}")

    def _is_model_available(self, model: ModelConfig) -> bool:
        if self.demo_mode:
            return True
        if not model.api_key_env:
            return True
        return bool(os.environ.get(model.api_key_env))

    def call_model(self, model: ModelConfig, prompt: str, timeout: int = 30, bypass_cache: bool = False, max_tokens: Optional[int] = None) -> str:
        """Execute a completion request against a model with OpenAI-compatible API format."""
        if max_tokens is None:
            max_tokens = 12000 if "coder" in [s.lower() for s in model.specialties] else 4096

        cache_key = self._get_cache_key(model.model_name, prompt)
        self._last_cache_hit = False
        if not self.no_cache and not bypass_cache:
            cached = self._get_cached_response(cache_key)
            if cached is not None:
                self.log(f"Cache hit for model {model.id} ({model.model_name})")
                self._last_cache_hit = True
                return cached

        try:
            if self.demo_mode:
                # Simulate rate limit on first attempt for fallback testing if requested or randomized
                if os.environ.get("SIMULATE_RATE_LIMIT") == "1":
                    os.environ.pop("SIMULATE_RATE_LIMIT", None)
                    raise RateLimitError(f"Simulated 429 Rate Limit for model {model.id}")
                if os.environ.get("SIMULATE_EMPTY_RESPONSE") == "1":
                    os.environ.pop("SIMULATE_EMPTY_RESPONSE", None)
                    content = "   \n "
                else:
                    content = f"[DEMO RESULT from {model.id} ({model.model_name})] Handled prompt: {prompt[:60]}..."
            else:
                api_key = os.environ.get(model.api_key_env, "")
                if not api_key:
                    raise ValueError(f"API key environment variable {model.api_key_env} not set for model {model.id}")

                url = f"{model.base_url.rstrip('/')}/chat/completions"
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "ai-router/1.0"
                }

                current_max_tokens = max_tokens
                content = None
                for attempt in range(2):
                    payload = {
                        "model": model.model_name,
                        "messages": [
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": 0.3,
                        "max_tokens": current_max_tokens
                    }

                    req = urllib.request.Request(
                        url,
                        data=json.dumps(payload).encode("utf-8"),
                        headers=headers,
                        method="POST"
                    )

                    try:
                        with urllib.request.urlopen(req, timeout=timeout) as response:
                            res_data = json.loads(response.read().decode("utf-8"))
                            content = res_data["choices"][0]["message"]["content"]
                        break
                    except urllib.error.HTTPError as e:
                        if e.code == 429:
                            raise RateLimitError(f"Rate limit (429) hit on model {model.id}")
                        body = e.read().decode("utf-8", errors="ignore")
                        if e.code == 400 and current_max_tokens > 4096 and ("max_tokens" in body.lower() or "token" in body.lower() or "limit" in body.lower() or "exceed" in body.lower()):
                            if attempt == 0:
                                self.log(f"API 400 error regarding max_tokens ({body}). Retrying once with max_tokens=4096...")
                                current_max_tokens = 4096
                                continue
                        raise RuntimeError(f"API HTTPError {e.code} for model {model.id}: {body}")
                    except Exception as e:
                        if "429" in str(e):
                            raise RateLimitError(f"Rate limit (429) hit on model {model.id}")
                        raise

            if not content or not content.strip():
                raise ValueError(f"Model {model.id} returned empty or whitespace-only response")

            if not self.no_cache and not bypass_cache:
                self._set_cached_response(cache_key, content)

            self._record_success(model.id)
            return content
        except Exception as e:
            if not (isinstance(e, ValueError) and "API key environment variable" in str(e)):
                self._record_failure(model.id)
            raise

    def health_check(self) -> List[Dict[str, Any]]:
        """Run health check on all models in registry."""
        import time

        print(f"🏥 [AIRouter] Running health check on {len(self.registry.models)} models...\n")
        
        results = []
        
        print(f"{'Model ID':<20} {'Provider/Model Name':<35} {'Status':<15} {'Latency':<10}")
        print("-" * 82)

        for model in self.registry.models:
            provider = get_provider(model)
            provider_model = f"{provider}/{model.model_name}"
            
            if not self.demo_mode and (not model.api_key_env or not os.environ.get(model.api_key_env)):
                status = "NO_KEY"
                latency_str = "-"
                print(f"{model.id:<20} {provider_model:<35} {status:<15} {latency_str:<10}")
                results.append({
                    "model_id": model.id,
                    "provider_model": provider_model,
                    "status": status,
                    "latency": None
                })
                continue

            start_time = time.time()
            try:
                if self.demo_mode:
                    time.sleep(0.01)
                    self.call_model(model, "Hi", timeout=5, bypass_cache=True)
                else:
                    self.call_model(model, "Hi", timeout=5, bypass_cache=True)
                
                elapsed = time.time() - start_time
                status = "OK"
                latency_str = f"{elapsed:.2f}s"
                results.append({
                    "model_id": model.id,
                    "provider_model": provider_model,
                    "status": status,
                    "latency": elapsed
                })
            except RateLimitError:
                elapsed = time.time() - start_time
                status = "RATE_LIMITED"
                latency_str = f"{elapsed:.2f}s"
                results.append({
                    "model_id": model.id,
                    "provider_model": provider_model,
                    "status": status,
                    "latency": elapsed
                })
            except Exception as e:
                elapsed = time.time() - start_time
                err_str = str(e)
                if "429" in err_str or isinstance(e, RateLimitError):
                    status = "RATE_LIMITED"
                else:
                    status = "ERROR"
                latency_str = f"{elapsed:.2f}s"
                results.append({
                    "model_id": model.id,
                    "provider_model": provider_model,
                    "status": status,
                    "latency": elapsed,
                    "error": err_str
                })

            print(f"{model.id:<20} {provider_model:<35} {status:<15} {latency_str:<10}")

        print("-" * 82)
        return results

    def execute_with_fallback(self, specialty: str, prompt: str) -> Dict[str, Any]:
        """Execute prompt against a model matching specialty, with automatic fallback on rate limit."""
        candidates = self.registry.find_by_specialty(specialty)
        if not candidates:
            candidates = self.registry.models
        candidates = self._rank_candidates(candidates, specialty)

        tried = []
        last_error = None
        failed_attempts = 0

        for model in candidates:
            if model.id in tried:
                continue
            if not self._is_model_available(model):
                self.log(f"Skipping model {model.id} because API key environment variable {model.api_key_env} is not set.")
                continue
            tried.append(model.id)
            try:
                self.log(f"Attempting specialty '{specialty}' with model '{model.id}'...")
                result = self.call_model(model, prompt)
                cache_hit = getattr(self, "_last_cache_hit", False)
                fallback_used = failed_attempts > 0
                return {
                    "success": True,
                    "model_id": model.id,
                    "model_name": model.model_name,
                    "output": result,
                    "cache_hit": cache_hit,
                    "fallback_used": fallback_used
                }
            except (RateLimitError, Exception) as e:
                last_error = e
                failed_attempts += 1
                self.log(f"Model {model.id} failed ({e}). Falling back to next available model...")

        return {
            "success": False,
            "error": str(last_error),
            "tried_models": tried,
            "cache_hit": False,
            "fallback_used": failed_attempts > 0
        }

    def plan_goal(self, goal: str) -> List[Dict[str, Any]]:
        """Ask planner model to split goal into subtasks."""
        planner_candidates = self.registry.find_by_specialty("planner")
        planner_candidates = self._rank_candidates(planner_candidates, "planner")
        planner = None
        for m in planner_candidates:
            if self._is_model_available(m):
                planner = m
                break
        if not planner:
            planner = planner_candidates[0] if planner_candidates else self.registry.models[0]

        planner_prompt = (
            f"You are an expert AI Planner. Break down the following goal into 2 to 4 distinct subtasks. "
            f"Assign an appropriate specialty to each subtask from: [coder, reviewer, writer, general].\n"
            f"Goal: {goal}\n\n"
            f"Respond STRICTLY in valid JSON list format of objects with keys: "
            f"'id', 'title', 'description', 'assigned_specialty'. No extra markdown or text outside JSON."
        )

        if self.demo_mode:
            self.log(f"Demo mode: Generating simulated plan for goal: '{goal}'")
            return [
                {
                    "id": 1,
                    "title": "Architecture & Implementation",
                    "description": f"Design and implement core components for: {goal}",
                    "assigned_specialty": "coder"
                },
                {
                    "id": 2,
                    "title": "Review & Security Check",
                    "description": f"Review implementation for correctness and potential issues in: {goal}",
                    "assigned_specialty": "reviewer"
                },
                {
                    "id": 3,
                    "title": "Documentation & Summary",
                    "description": f"Write clear documentation and usage summary for: {goal}",
                    "assigned_specialty": "writer"
                }
            ]

        try:
            response_text = self.call_model(planner, planner_prompt)
            # Clean markdown code blocks if present
            cleaned = response_text.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            subtasks = json.loads(cleaned.strip())
            if isinstance(subtasks, list) and len(subtasks) > 0:
                return subtasks
        except Exception as e:
            self.log(f"Planner model failed or returned invalid JSON ({e}). Using default decomposition.")

        # Fallback default plan
        return [
            {
                "id": 1,
                "title": "Core Implementation",
                "description": f"Implement core logic for goal: {goal}",
                "assigned_specialty": "coder"
            },
            {
                "id": 2,
                "title": "Review",
                "description": f"Review implementation for goal: {goal}",
                "assigned_specialty": "reviewer"
            }
        ]

    def run(self, goal: str, output_file: Optional[str] = None) -> Dict[str, Any]:
        import time

        print(f"🚀 [AIRouter] Starting goal execution: {goal}")
        
        # Step 1: Plan
        subtasks = self.plan_goal(goal)
        print(f"📋 Planner generated {len(subtasks)} subtasks.")

        results = []
        total_subtask_time = 0.0
        cache_hits_count = 0
        fallbacks_count = 0
        success_count = 0

        for task in subtasks:
            task_id = task.get("id", 1)
            title = task.get("title", "Subtask")
            desc = task.get("description", "")
            specialty = task.get("assigned_specialty", "general")

            print(f"\n--- Executing Subtask {task_id}: {title} (Specialty: {specialty}) ---")
            prompt = f"Subtask: {title}\nDescription: {desc}\nOriginal Goal: {goal}"

            if results:
                prompt += "\n\nPrevious Completed Subtasks Summary/Output:\n"
                for r in results:
                    rt = r["subtask"]
                    re = r["execution"]
                    if re.get("success"):
                        out = re.get("output", "")
                        prompt += f"- Subtask {rt.get('id')}: {rt.get('title')} ({rt.get('assigned_specialty')})\n  Output: {out}\n"
            
            start_time = time.time()
            exec_res = self.execute_with_fallback(specialty, prompt)
            elapsed = time.time() - start_time
            total_subtask_time += elapsed

            exec_res["elapsed_seconds"] = elapsed
            results.append({
                "subtask": task,
                "execution": exec_res
            })

            model_used = exec_res.get("model_id", "none")
            cache_hit_str = "yes" if exec_res.get("cache_hit") else "no"
            fallback_used_str = "yes" if exec_res.get("fallback_used") else "no"

            if exec_res.get("cache_hit"):
                cache_hits_count += 1
            if exec_res.get("fallback_used"):
                fallbacks_count += 1

            if exec_res["success"]:
                success_count += 1
                print(f"✅ Success via model: {model_used}")
                print(f"Output preview: {exec_res['output'][:120]}...")
            else:
                print(f"❌ Failed: {exec_res.get('error')}")

            print(f"📊 Subtask Stats | Model: {model_used} | Cache Hit: {cache_hit_str} | Fallback Used: {fallback_used_str} | Elapsed: {elapsed:.2f}s")

        print(f"\n📈 Summary: Completed {success_count}/{len(subtasks)} subtasks successfully in {total_subtask_time:.2f}s (Cache Hits: {cache_hits_count}, Fallbacks Used: {fallbacks_count})")

        final_report = {
            "goal": goal,
            "subtasks_count": len(subtasks),
            "results": results
        }

        report_md = f"# AI Router Execution Report\n\n**Goal:** {goal}\n\n## Subtask Results\n\n"
        for item in results:
            t = item["subtask"]
            e = item["execution"]
            report_md += f"### Subtask {t.get('id')}: {t.get('title')}\n"
            report_md += f"- **Specialty:** {t.get('assigned_specialty')}\n"
            report_md += f"- **Status:** {'Success (' + e.get('model_id', '') + ')' if e.get('success') else 'Failed'}\n"
            report_md += f"- **Details:**\n\n{e.get('output', e.get('error'))}\n\n---\n"

        if output_file:
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(report_md)
            print(f"\n💾 Saved final report to {output_file}")

        print("\n=== Final Combined Report ===")
        print(report_md)
        return final_report

    def safe_path(self, workspace_dir: str, target_path: str) -> str:
        base = os.path.abspath(workspace_dir)
        if os.path.isabs(target_path):
            abs_target = os.path.abspath(target_path)
        else:
            abs_target = os.path.abspath(os.path.join(base, target_path))
        common = os.path.commonpath([base, abs_target])
        if common != base:
            raise ValueError(f"Path traversal blocked: {target_path} is outside workspace {base}")
        return abs_target

    def _select_redteam_reviewer(self, coder_model_id: str) -> Optional[ModelConfig]:
        coder_model = None
        for m in self.registry.models:
            if m.id == coder_model_id:
                coder_model = m
                break
        
        coder_provider = get_provider(coder_model) if coder_model else None
        
        candidates = self.registry.find_by_specialty("reviewer")
        # Filter for different provider
        cross_provider_candidates = [
            m for m in candidates 
            if self._is_model_available(m) and get_provider(m) != coder_provider
        ]
        
        if cross_provider_candidates:
            return self._rank_candidates(cross_provider_candidates, "reviewer")[0]
        
        # Fallback to any available reviewer if no cross-provider available
        available_candidates = [m for m in candidates if self._is_model_available(m)]
        if available_candidates:
            return self._rank_candidates(available_candidates, "reviewer")[0]
            
        return None

    def run_workspace(self, workspace_dir: str, goal: str, auto_approve: bool = False, redteam: bool = False) -> Dict[str, Any]:
        abs_workspace = os.path.abspath(workspace_dir)
        if not os.path.isdir(abs_workspace):
            raise NotADirectoryError(f"Workspace directory does not exist: {workspace_dir}")

        print(f"🛠️ [AIRouter] Starting workspace mode in: {abs_workspace}")
        print(f"🎯 Goal: {goal}")

        repair_attempts = 2
        current_attempt = 0
        last_error = ""
        redteam_repair_done = False
        redteam_model_id = None

        while current_attempt <= repair_attempts:
            files_dict = read_workspace_files(abs_workspace)
            files_desc = "\n".join([f"### File: {path}\n```\n{content}\n```" for path, content in files_dict.items()])

            if current_attempt == 0:
                prompt = (
                    f"You are an expert AI Coder. You are working in workspace directory: {abs_workspace}.\n"
                    f"User Goal / Task: {goal}\n\n"
                    f"Existing workspace files:\n{files_desc}\n\n"
                    f"Return your requested file edits as a JSON array of objects with keys \"path\" (relative path to file) and \"content\" (complete new file content).\n"
                    f"Respond STRICTLY in valid JSON array format. No extra markdown or text outside JSON."
                )
            else:
                prompt = (
                    f"You are an expert AI Coder. Your previous file edits caused the following compilation or test failure:\n"
                    f"{last_error}\n\n"
                    f"Please fix the code and return a corrected JSON array of objects with keys \"path\" and \"content\".\n"
                    f"Respond STRICTLY in valid JSON array format. No extra markdown or text outside JSON."
                )

            self.log(f"Calling coder model for workspace task (attempt {current_attempt + 1})...")
            
            if self.demo_mode and "SIMULATE_EMPTY_RESPONSE" not in os.environ:
                if current_attempt == 0:
                    res = {
                        "success": True,
                        "model_id": "demo-coder",
                        "output": json.dumps([
                            {"path": "solution.py", "content": "def run():\n    return 42\n"},
                            {"path": "test_solution.py", "content": "from solution import run\ndef test_run():\n    assert run() == 42\n"}
                        ])
                    }
                else:
                    res = {
                        "success": True,
                        "model_id": "demo-coder",
                        "output": json.dumps([
                            {"path": "solution.py", "content": "def run():\n    return 42\n"},
                            {"path": "test_solution.py", "content": "from solution import run\ndef test_run():\n    assert run() == 42\n"}
                        ])
                    }
            else:
                res = self.execute_with_fallback("coder", prompt)

            if not res["success"]:
                return {"success": False, "error": f"Coder model failed to execute: {res.get('error')}"}

            output_text = res["output"].strip()
            if output_text.startswith("```json"):
                output_text = output_text[7:]
            if output_text.startswith("```"):
                output_text = output_text[3:]
            if output_text.endswith("```"):
                output_text = output_text[:-3]
            output_text = output_text.strip()

            try:
                edits = json.loads(output_text)
                if not isinstance(edits, list):
                    raise ValueError("Model response is not a JSON list of edits")
            except Exception as e:
                last_error = f"Failed to parse JSON response from coder model: {e}\nRaw response:\n{output_text}"
                print(f"❌ {last_error}")
                current_attempt += 1
                continue

            for edit in edits:
                rel_path = edit.get("path")
                new_content = edit.get("content")
                if not rel_path or new_content is None:
                    continue

                try:
                    target_path = self.safe_path(abs_workspace, rel_path)
                except Exception as e:
                    print(f"❌ Security violation / Path traversal blocked for path '{rel_path}': {e}")
                    continue

                old_content = ""
                if os.path.exists(target_path):
                    try:
                        with open(target_path, "r", encoding="utf-8") as f:
                            old_content = f.read()
                    except Exception:
                        pass

                diff_str = show_diff(old_content, new_content, rel_path)
                approved = auto_approve
                if not auto_approve:
                    approved = prompt_user_approval(rel_path, diff_str)
                else:
                    print(f"\n--- Proposed Diff for {rel_path} (Auto-Approved) ---")
                    print(diff_str if diff_str else "(New file or no changes)")

                if approved:
                    os.makedirs(os.path.dirname(target_path), exist_ok=True)
                    with open(target_path, "w", encoding="utf-8") as f:
                        f.write(new_content)
                    print(f"💾 Written file: {rel_path}")
                else:
                    print(f"🚫 Skipped file: {rel_path}")

            print("🔍 Running validation (py_compile & pytest)...")
            val_success, val_error = validate_workspace(abs_workspace)
            
            if val_success and redteam and not redteam_repair_done:
                print(f"🛡️ [Red-Team] Starting adversarial review (Coder: {res['model_id']})...")
                reviewer = self._select_redteam_reviewer(res["model_id"])
                if not reviewer:
                    print("⚠️ No reviewer available for red-team.")
                else:
                    redteam_model_id = reviewer.id
                    rt_prompt = (
                        f"You are an expert Security Reviewer. Review the following code for edge-case and security vulnerabilities.\n"
                        f"Goal: {goal}\n\nExisting workspace files:\n{files_desc}\n\n"
                        f"Write adversarial edge-case and security pytest tests to uncover bugs.\n"
                        f"Respond STRICTLY in JSON format: {{\"path\": \"test_redteam.py\", \"content\": \"...\"}}. No extra markdown or text outside JSON."
                    )
                    
                    try:
                        if self.demo_mode:
                            rt_content = "def test_adversarial():\n    # Simulated adversarial failure\n    assert False, \"Simulated Red-Team Catch\""
                            rt_output = json.dumps({"path": "test_redteam.py", "content": rt_content})
                        else:
                            rt_output = self.call_model(reviewer, rt_prompt)
                        
                        cleaned_rt = rt_output.strip()
                        if cleaned_rt.startswith("```json"): cleaned_rt = cleaned_rt[7:]
                        if cleaned_rt.startswith("```"): cleaned_rt = cleaned_rt[3:]
                        if cleaned_rt.endswith("```"): cleaned_rt = cleaned_rt[:-3]
                        
                        rt_data = json.loads(cleaned_rt.strip())
                        rt_path = self.safe_path(abs_workspace, rt_data["path"])
                        with open(rt_path, "w", encoding="utf-8") as f:
                            f.write(rt_data["content"])
                        print(f"🛡️ [Red-Team] Generated adversarial tests: {rt_data['path']}")
                        
                        # Validate test_redteam.py
                        py_compile.compile(rt_path, doraise=True)
                        rt_res = subprocess.run(
                            [sys.executable, "-m", "pytest", rt_path, "-v"],
                            cwd=abs_workspace, capture_output=True, text=True, timeout=60
                        )
                        
                        if rt_res.returncode != 0:
                            print(f"🛡️ [Red-Team] 🚩 Red-Team caught an issue!")
                            last_error = f"Red-Team adversarial test failure:\n{rt_res.stdout}\n{rt_res.stderr}"
                            val_success = False
                            redteam_repair_done = True # We only do 1 repair round for redteam
                            current_attempt += 1
                            continue
                        else:
                            print(f"🛡️ [Red-Team] ✅ No issues caught by Red-Team.")
                            print(f"🚩 Red-Team Summary: Coder({res['model_id']}) vs Red-Team({redteam_model_id}) | Result: Clean")
                    except Exception as e:
                        print(f"🛡️ [Red-Team] ⚠️ Red-Team check failed to execute: {e}")

            if val_success:
                if redteam and redteam_model_id:
                    print(f"🚩 Red-Team Summary: Coder({res['model_id']}) vs Red-Team({redteam_model_id}) | Result: Patched")
                print("✅ Workspace validation passed successfully!")
                return {"success": True, "attempts": current_attempt + 1}
            else:
                last_error = val_error
                print(f"❌ Validation failed on attempt {current_attempt + 1}:\n{last_error}")
                current_attempt += 1

        print(f"❌ Workspace task failed after {repair_attempts} repair attempts.")
        return {"success": False, "error": last_error, "attempts": current_attempt}


def main():
    parser = argparse.ArgumentParser(description="Zero-dependency Python 3 Multi-Model AI Router")
    parser.add_argument("--goal", type=str, help="High-level goal for the AI router")
    parser.add_argument("--workspace", type=str, help="Path to workspace directory for Claude Code-style editing")
    parser.add_argument("--auto-approve", action="store_true", help="Automatically approve file edits without interactive prompt")
    parser.add_argument("--models", type=str, default="models.json", help="Path to models registry JSON")
    parser.add_argument("--output", type=str, help="Path to save output report file")
    parser.add_argument("--demo", action="store_true", help="Run offline demo mode without API keys")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging")
    parser.add_argument("--no-cache", action="store_true", help="Bypass response cache")
    parser.add_argument("--health-check", action="store_true", help="Run health check on all models in registry")
    parser.add_argument("--redteam", action="store_true", help="Enable red-team adversarial review in workspace mode")

    args = parser.parse_args()

    if not args.goal and not args.demo and not args.health_check and not args.workspace:
        parser.print_help()
        print("\nError: --goal is required (or use --demo, --health-check, or --workspace).")
        sys.exit(1)

    registry = ModelRegistry(args.models)
    router = AIRouter(registry, demo_mode=args.demo, verbose=args.verbose, no_cache=args.no_cache)

    if args.health_check:
        router.health_check()
        return

    if args.workspace:
        goal = args.goal or "Examine and improve workspace files as requested"
        router.run_workspace(args.workspace, goal, auto_approve=args.auto_approve, redteam=args.redteam)
        return

    goal = args.goal or "Build a scalable web scraper with rate limiting and error handling"
    router.run(goal, output_file=args.output)


if __name__ == "__main__":
    main()

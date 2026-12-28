#!/usr/bin/env python3
"""Zero-dependency Python 3 multi-model AI router.

Supports registry loading (models.json), task decomposition by a planner model,
model matching by specialty tags, automatic 429/rate-limit fallback execution,
and a fully offline --demo mode.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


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

    def call_model(self, model: ModelConfig, prompt: str, timeout: int = 30, bypass_cache: bool = False) -> str:
        """Execute a completion request against a model with OpenAI-compatible API format."""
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
                payload = {
                    "model": model.model_name,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 4096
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
                except urllib.error.HTTPError as e:
                    if e.code == 429:
                        raise RateLimitError(f"Rate limit (429) hit on model {model.id}")
                    body = e.read().decode("utf-8", errors="ignore")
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


def main():
    parser = argparse.ArgumentParser(description="Zero-dependency Python 3 Multi-Model AI Router")
    parser.add_argument("--goal", type=str, help="High-level goal for the AI router")
    parser.add_argument("--models", type=str, default="models.json", help="Path to models registry JSON")
    parser.add_argument("--output", type=str, help="Path to save output report file")
    parser.add_argument("--demo", action="store_true", help="Run offline demo mode without API keys")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging")
    parser.add_argument("--no-cache", action="store_true", help="Bypass response cache")
    parser.add_argument("--health-check", action="store_true", help="Run health check on all models in registry")

    args = parser.parse_args()

    if not args.goal and not args.demo and not args.health_check:
        parser.print_help()
        print("\nError: --goal is required (or use --demo or --health-check).")
        sys.exit(1)

    registry = ModelRegistry(args.models)
    router = AIRouter(registry, demo_mode=args.demo, verbose=args.verbose, no_cache=args.no_cache)

    if args.health_check:
        router.health_check()
        return

    goal = args.goal or "Build a scalable web scraper with rate limiting and error handling"
    router.run(goal, output_file=args.output)


if __name__ == "__main__":
    main()

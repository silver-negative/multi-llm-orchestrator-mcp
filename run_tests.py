import asyncio, sys, os, logging, json, shutil
from datetime import datetime
from pathlib import Path
from typing import get_args
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.callbacks import get_usage_metadata_callback
from orchestrator import TaskState, create_app
from orchestrator.config import (get_planner_llm, get_executor_llm,
                                 get_subtask_reviewer_llm, get_reviewer_llm)
from benchmarks import run_gaia, run_llm_as_a_judge

load_dotenv()

async def main(benchmark="gaia"):
    orchestrator_app = create_app()

    singular_llm = ChatOpenAI(
        model=os.environ["PLANNER_MODEL"],
        api_key=os.getenv("PLANNER_API_KEY", os.environ["API_KEY"]),
        base_url=os.getenv("PLANNER_BASE_URL", os.environ["BASE_URL"]),
        temperature=0.3,
        timeout=600,
        max_retries=0,
    )

    if benchmark == "gaia":
        await run_gaia(orchestrator_app, singular_llm)
    elif benchmark == "judge":
        await run_llm_as_a_judge(orchestrator_app, singular_llm)

if __name__ == "__main__":
    benchmark = sys.argv[1] if len(sys.argv) > 1 else "gaia"
    if benchmark not in ("gaia", "judge"):
        print("Использование: python run_tests.py gaia|judge")
        sys.exit(1)
    asyncio.run(main(benchmark))

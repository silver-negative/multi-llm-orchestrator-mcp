async def run_gaia(first_model, second_model):
    from .gaia.run_pace import main

    await main(app=first_model, singular_llm=second_model)

async def run_llm_as_a_judge(first_model, second_model):
    from .llm_as_a_judge.run_eval import main

    await main(orchestrator_app=first_model, singular_llm=second_model)
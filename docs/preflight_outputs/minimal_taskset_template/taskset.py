"""Minimal pure-trace verifiers v1 taskset used to prove the packaging contract."""

import verifiers.v1 as vf


class PreflightDemoData(vf.TaskData):
    answer: str


class PreflightDemoTask(vf.Task[PreflightDemoData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.metric
    async def replied(self, trace: vf.Trace) -> float:
        return float(bool(trace.last_reply))

    @vf.reward(weight=1.0)
    async def exact_match(self, trace: vf.Trace) -> float:
        return float((trace.last_reply or "").strip() == self.data.answer)


class PreflightDemoConfig(vf.TasksetConfig):
    num_tasks: int = 3


class PreflightDemoTaskset(vf.Taskset[PreflightDemoTask, PreflightDemoConfig]):
    def load(self) -> list[PreflightDemoTask]:
        return [
            PreflightDemoTask(
                PreflightDemoData(
                    id=f"preflight-{i}",
                    name=f"add-{i}",
                    prompt=f"What is {i} + {i}? Reply with the number only.",
                    answer=str(2 * i),
                ),
                self.config.task,
            )
            for i in range(self.config.num_tasks)
        ]

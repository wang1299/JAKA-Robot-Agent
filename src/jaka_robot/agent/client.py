"""Lazy OpenAI-compatible client with task cancellation."""

from jaka_robot.settings import API_KEY, BASE_URL


def _client():
    """DashScope OpenAI 兼容客户端 (懒导入 openai)。"""
    from openai import OpenAI
    if not API_KEY:
        raise RuntimeError("未设置 DASHSCOPE_API_KEY")
    from jaka_robot.agent.runtime import CancellationClient
    return CancellationClient(OpenAI(api_key=API_KEY, base_url=BASE_URL))

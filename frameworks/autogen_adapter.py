"""AutoGen framework adapter"""
import time
from typing import Dict, Any, List
from .base_adapter import BaseAdapter
from core.models import BenchmarkTask, TaskResult

class AutoGenAdapter(BaseAdapter):
    """Adapter for Microsoft AutoGen framework"""
    
    def __init__(self):
        self.assistant = None
        self.user_proxy = None
        self.trace = []
    
    def initialize_agent(self, config: Dict[str, Any]) -> None:
        """Initialize AutoGen agents"""
        try:
            import autogen
            from autogen import AssistantAgent, UserProxyAgent
            
            llm_config = {
                "model": config.get("model", "gpt-4"),
                "api_key": config.get("api_key"),
                "temperature": config.get("temperature", 0.7)
            }
            
            self.assistant = AssistantAgent(
                name="assistant",
                llm_config=llm_config
            )
            
            self.user_proxy = UserProxyAgent(
                name="user_proxy",
                human_input_mode="NEVER",
                code_execution_config={"use_docker": False}
            )
        except ImportError:
            raise ImportError("AutoGen not installed. Install with: pip install pyautogen")
    
    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        """Execute task using AutoGen"""
        start_time = time.time()
        
        try:
            self.user_proxy.initiate_chat(
                self.assistant,
                message=task.prompt
            )
            
            messages = self.user_proxy.chat_messages[self.assistant]
            final_response = messages[-1]["content"] if messages else ""
            
            latency = time.time() - start_time
            
            return TaskResult(
                output=final_response,
                success=False,  # Evaluation done by benchmark
                num_turns=len(messages),
                trace=messages,
                latency=latency,
                tokens=self._estimate_tokens(messages),
                tool_calls=self._count_tool_calls(messages)
            )
        except Exception as e:
            return TaskResult(
                output=str(e),
                success=False,
                num_turns=0,
                trace=[],
                latency=time.time() - start_time
            )
    
    def get_trace(self) -> List[Dict]:
        """Return execution trace"""
        return self.trace
    
    def reset(self) -> None:
        """Reset agent state"""
        self.trace = []
        if self.user_proxy:
            self.user_proxy.reset()
    
    def _estimate_tokens(self, messages: List[Dict]) -> int:
        """Estimate token count from messages"""
        total_chars = sum(len(m.get("content", "")) for m in messages)
        return total_chars // 4  # Rough estimate: 4 chars per token
    
    def _count_tool_calls(self, messages: List[Dict]) -> int:
        """Count tool calls in messages"""
        return sum(1 for m in messages if m.get("role") == "function")

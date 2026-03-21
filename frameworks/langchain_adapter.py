"""LangChain framework adapter"""
import time
from typing import Dict, Any, List
from .base_adapter import BaseAdapter
from core.models import BenchmarkTask, TaskResult

class LangChainAdapter(BaseAdapter):
    """Adapter for LangChain framework"""
    
    def __init__(self):
        self.agent = None
        self.executor = None
        self.trace = []
    
    def initialize_agent(self, config: Dict[str, Any]) -> None:
        """Initialize LangChain agent"""
        try:
            from langchain.agents import AgentExecutor, create_react_agent
            from langchain_openai import ChatOpenAI
            from langchain.prompts import PromptTemplate
            
            llm = ChatOpenAI(
                model=config.get("model", "gpt-4"),
                temperature=config.get("temperature", 0.7),
                api_key=config.get("api_key")
            )
            
            tools = self._load_tools(config.get("tools", []))
            
            prompt = PromptTemplate.from_template(
                "Answer the following question: {input}\n\n{agent_scratchpad}"
            )
            
            self.agent = create_react_agent(llm, tools, prompt)
            self.executor = AgentExecutor(
                agent=self.agent,
                tools=tools,
                verbose=True,
                max_iterations=config.get("max_iterations", 10)
            )
        except ImportError:
            raise ImportError("LangChain not installed. Install with: pip install langchain langchain-openai")
    
    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        """Execute task using LangChain"""
        start_time = time.time()
        
        try:
            result = self.executor.invoke({"input": task.prompt})
            latency = time.time() - start_time
            
            intermediate_steps = result.get("intermediate_steps", [])
            
            return TaskResult(
                output=result.get("output", ""),
                success=False,  # Evaluation done by benchmark
                num_turns=len(intermediate_steps),
                trace=intermediate_steps,
                latency=latency,
                tokens=self._estimate_tokens(result),
                tool_calls=len(intermediate_steps)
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
    
    def _load_tools(self, tool_names: List[str]) -> List:
        """Load tools by name"""
        from langchain.tools import Tool
        
        tools = []
        for name in tool_names:
            if name == "wikipedia_search":
                tools.append(Tool(
                    name="wikipedia_search",
                    func=lambda q: f"Search results for: {q}",
                    description="Search Wikipedia"
                ))
        return tools
    
    def _estimate_tokens(self, result: Dict) -> int:
        """Estimate token count from result"""
        output = result.get("output", "")
        return len(output) // 4

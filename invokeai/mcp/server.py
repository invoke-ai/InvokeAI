"""MCP server construction."""

from mcp.server.mcpserver import MCPServer

from invokeai.mcp.catalog import describe_workflow, list_shared_workflows
from invokeai.mcp.gallery import list_boards, search_gallery
from invokeai.mcp.jobs import get_job_results, get_job_status
from invokeai.mcp.media import get_media
from invokeai.mcp.models import list_models
from invokeai.mcp.submission import acknowledge_submission, submit_workflow
from invokeai.mcp.uploads import upload_media


def create_mcp_server() -> MCPServer:
    server = MCPServer(name="InvokeAI")
    server.add_tool(list_shared_workflows)
    server.add_tool(list_models)
    server.add_tool(describe_workflow)
    server.add_tool(submit_workflow)
    server.add_tool(acknowledge_submission)
    server.add_tool(get_job_status)
    server.add_tool(get_job_results)
    server.add_tool(list_boards)
    server.add_tool(search_gallery)
    server.add_tool(get_media)
    server.add_tool(upload_media)
    return server

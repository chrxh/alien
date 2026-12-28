#pragma once

#include <vector>

#include <Base/Singleton.h>

#include <Data/Descs.h>

#include <Network/McpServer.h>
#include <McpTools/Interface/McpToolContext.h>

class McpMassOperationTools
{
    MAKE_SINGLETON(McpMassOperationTools);

public:
    std::vector<McpTool> getTools(McpToolContext& context);

private:
    McpToolResult applyMassOperations(boost::json::object const& arguments) const;

    McpToolContext* _context = nullptr;
};

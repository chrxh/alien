#pragma once

#include <string_view>

namespace Shaders
{
    std::string_view const CellTypeOverlayGS = R"(
#version 450
layout (points) in;
layout (triangle_strip, max_vertices = 4) out;

in vec3 vColor[];
in int vCellType[];
in int vObjectType[];
in vec2 vWorldPos[];

out vec3 gColor;
out vec2 gQuadCoord;
out vec2 gTexCoord;
out vec2 gWorldPos;

uniform vec2 viewportSize;
uniform float zoom;
uniform float radius;
uniform float renderScale;

// Object type constants (matching ObjectType_ enum)
const int ObjectType_ElasticSolid = 0;
const int ObjectType_Fluid = 1;
const int ObjectType_FreeCell = 2;
const int ObjectType_Cell = 3;
const int ObjectType_RigidSolid = 4;

// Number of cell types (matching CellType_Count)
const int CellType_Count = 14;

// Outputs are undefined after EmitVertex, so each vertex sets all of them
void emitVertex(vec4 position, vec2 quadCoord, vec2 texCoord)
{
    gl_Position = position;
    gQuadCoord = quadCoord;
    gTexCoord = texCoord;
    gColor = vColor[0];
    gWorldPos = vWorldPos[0];
    EmitVertex();
}

void main()
{
    int objectType = vObjectType[0];
    int cellType = vCellType[0];
    
    // Determine texture row based on object type:
    // - ObjectType_Cell: use cell type (rows 0-13)
    // - ObjectType_ElasticSolid: row 14 ("Elastic")
    // - ObjectType_Fluid: row 15 ("Fluid")
    // - ObjectType_FreeCell: row 16 ("Free Cell")
    // - ObjectType_RigidSolid: row 17 ("Rigid")
    int textureRow;
    if (objectType == ObjectType_Cell) {
        textureRow = cellType;
    } else if (objectType == ObjectType_ElasticSolid) {
        textureRow = CellType_Count;  // Row 14
    } else if (objectType == ObjectType_Fluid) {
        textureRow = CellType_Count + 1;  // Row 15
    } else if (objectType == ObjectType_FreeCell) {
        textureRow = CellType_Count + 2;  // Row 16
    } else {
        textureRow = CellType_Count + 3;  // Row 17 (ObjectType_RigidSolid)
    }
    
    // Calculate size in NDC coordinates
    float clampedZoom = min(40, zoom / renderScale);
    float ndcWidth = 480.0 * renderScale / viewportSize.x * 2.0 * clampedZoom / 30;
    float ndcHeight = 20.0 * renderScale / viewportSize.y * 2.0 * clampedZoom / 30;
    
    // Get center position (cell position)
    vec4 center = gl_in[0].gl_Position;
    
    // Offset for text position (to the right of the cell)
    center.x = center.x + (radius * 0.25) / viewportSize.x;
    center.y = center.y - (radius * 0.25) / viewportSize.y;
    
    // Calculate texture coordinates for this row
    // Texture atlas has 18 rows (14 cell types + 4 object types), each row is 20 pixels of texture height
    float texRowHeight = 20.0 / 512.0;
    float texMinY = float(textureRow) * texRowHeight;
    float texMaxY = float(textureRow + 1) * texRowHeight - 1.0 / 512.0;
    
    // Generate quad (4 vertices as triangle strip) positioned to the right of the cell
    // Bottom-left
    emitVertex(vec4(center.x, center.y - ndcHeight * 0.5, center.z, 1.0), vec2(0.0, 1.0), vec2(0.0, texMaxY));
    
    // Bottom-right
    emitVertex(vec4(center.x + ndcWidth, center.y - ndcHeight * 0.5, center.z, 1.0), vec2(1.0, 1.0), vec2(1.0, texMaxY));
    
    // Top-left
    emitVertex(vec4(center.x, center.y + ndcHeight * 0.5, center.z, 1.0), vec2(0.0, 0.0), vec2(0.0, texMinY));
    
    // Top-right
    emitVertex(vec4(center.x + ndcWidth, center.y + ndcHeight * 0.5, center.z, 1.0), vec2(1.0, 0.0), vec2(1.0, texMinY));
    
    EndPrimitive();
}
)";
}

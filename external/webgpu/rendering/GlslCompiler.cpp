#include <Rendering/Impl/GlslCompiler.h>

#include <cstring>

/************************************************************************/
/* The shader modules translate the GLSL source themselves, so it is    */
/* only padded to whole words with spaces.                              */
/************************************************************************/
std::vector<uint32_t> GlslCompiler::compile(VkShaderStageFlagBits, std::string const& source)
{
    std::vector<uint32_t> result((source.size() + sizeof(uint32_t) - 1) / sizeof(uint32_t), 0x20202020);
    std::memcpy(result.data(), source.data(), source.size());
    return result;
}

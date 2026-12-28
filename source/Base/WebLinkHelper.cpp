#include "WebLinkHelper.h"

#if defined(_WIN32)
#include <windows.h>
#elif defined(__EMSCRIPTEN__)
#include <emscripten.h>
#else
#include <thread>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

void WebLinkHelper::openInBrowser(std::string const& url)
{
#if defined(_WIN32)
    ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#elif defined(__EMSCRIPTEN__)
    EM_ASM({ window.open(UTF8ToString($0), "_blank", "noopener"); }, url.c_str());
#else
    std::string program = "xdg-open";
    auto argument = url;
    char* arguments[] = {program.data(), argument.data(), nullptr};
    pid_t processId = 0;
    if (posix_spawnp(&processId, program.c_str(), nullptr, nullptr, arguments, environ) == 0) {
        std::thread([processId] { waitpid(processId, nullptr, 0); }).detach();
    }
#endif
}

void WebLinkHelper::openInFileManager(std::filesystem::path const& folder)
{
#ifdef _WIN32
    ShellExecuteW(nullptr, L"open", folder.wstring().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
    openInBrowser(folder.string());
#endif
}

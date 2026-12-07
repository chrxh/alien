#include "WebLinkHelper.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <thread>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <crt_externs.h>
#endif
#endif

void WebLinkHelper::openInBrowser(std::string const& url)
{
#ifdef _WIN32
    ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
#ifdef __APPLE__
    std::string program = "/usr/bin/open";
    auto environment = *_NSGetEnviron();
#else
    std::string program = "xdg-open";
    auto environment = environ;
#endif
    auto argument = url;
    char* arguments[] = {program.data(), argument.data(), nullptr};
    pid_t processId = 0;
    if (posix_spawnp(&processId, program.c_str(), nullptr, nullptr, arguments, environment) == 0) {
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

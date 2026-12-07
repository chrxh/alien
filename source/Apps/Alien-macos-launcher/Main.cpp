#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <CoreFoundation/CoreFoundation.h>

#include <libproc.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/file.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace
{
    volatile sig_atomic_t stopSignal = 0;
    constexpr uint64_t MEMORY_LIMIT = uint64_t(16) << 30;
    constexpr uint64_t SWAP_GROWTH_LIMIT = uint64_t(256) << 20;

    void receiveSignal(int value)
    {
        stopSignal = value;
    }

    template <typename T>
    T readSystem(char const* name)
    {
        T result{};
        auto size = sizeof(result);
        if (sysctlbyname(name, &result, &size, nullptr, 0) != 0 || size != sizeof(result))
        {
            throw std::runtime_error(std::string("Cannot monitor ") + name);
        }
        return result;
    }

    uint64_t footprint(pid_t group)
    {
        auto bytes = proc_listpids(PROC_PGRP_ONLY, uint32_t(group), nullptr, 0);
        if (bytes <= 0)
        {
            throw std::runtime_error("Cannot enumerate ALIEN processes");
        }
        std::vector<pid_t> members(bytes / sizeof(pid_t) + 64);
        bytes = proc_listpids(PROC_PGRP_ONLY, uint32_t(group), members.data(), int(members.size() * sizeof(pid_t)));
        if (bytes <= 0)
        {
            throw std::runtime_error("Cannot enumerate ALIEN processes");
        }
        uint64_t total = 0;
        for (std::size_t i = 0; i < std::size_t(bytes) / sizeof(pid_t); ++i)
        {
            rusage_info_v2 usage{};
            if (proc_pid_rusage(members.at(i), RUSAGE_INFO_V2, reinterpret_cast<rusage_info_t*>(&usage)) == 0)
            {
                total += usage.ri_phys_footprint;
            }
            else if (members.at(i) == group && kill(group, 0) == 0)
            {
                throw std::runtime_error("Cannot monitor ALIEN memory");
            }
        }
        return total;
    }

    std::filesystem::path executablePath()
    {
        uint32_t size = 0;
        _NSGetExecutablePath(nullptr, &size);
        std::vector<char> buffer(size);
        if (_NSGetExecutablePath(buffer.data(), &size) != 0)
        {
            throw std::runtime_error("Cannot locate the application bundle");
        }
        return std::filesystem::canonical(buffer.data());
    }

    void setEnvironment(char const* name, std::string const& value)
    {
        if (setenv(name, value.c_str(), 1) != 0)
        {
            throw std::runtime_error(std::string("Cannot configure ") + name);
        }
    }

    void stopChild(pid_t child)
    {
        kill(-child, SIGTERM);
        for (int attempt = 0; attempt < 100; ++attempt)
        {
            if (waitpid(child, nullptr, WNOHANG) == child)
            {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        kill(-child, SIGKILL);
        waitpid(child, nullptr, 0);
    }
}

int main(int argc, char** argv)
try
{
    auto macos = executablePath().parent_path();
    auto resources = macos.parent_path() / "Resources";
    auto frameworks = macos.parent_path() / "Frameworks";
    auto home = std::getenv("HOME");
    auto overrideDirectory = std::getenv("ALIEN_MACOS_DATA_DIR");
    if (overrideDirectory == nullptr && (home == nullptr || *home == '\0'))
    {
        throw std::runtime_error("HOME is unavailable");
    }
    auto data = overrideDirectory != nullptr ? std::filesystem::path(overrideDirectory)
        : std::filesystem::path(home) / "Library/Application Support/ALIEN";
    data = std::filesystem::absolute(data);
    std::filesystem::create_directories(data / "resources");
    auto lockFile = open((data / "launch.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (lockFile < 0 || flock(lockFile, LOCK_EX | LOCK_NB) != 0)
    {
        throw std::runtime_error("ALIEN is already running in this data directory, or the directory is not writable");
    }
    for (auto const& entry : std::filesystem::recursive_directory_iterator(resources / "resources"))
    {
        auto relative = entry.path().lexically_relative(resources / "resources");
        auto target = data / "resources" / relative;
        if (entry.is_directory())
        {
            std::filesystem::create_directories(target);
        }
        else if (entry.is_regular_file() && *relative.begin() != "autosave")
        {
            std::filesystem::copy_file(entry.path(), target, std::filesystem::copy_options::overwrite_existing);
        }
    }
    std::filesystem::current_path(data);
    std::ofstream log(data / "launcher.log");
    setEnvironment("DYLD_LIBRARY_PATH", frameworks.string());
    setEnvironment("VK_DRIVER_FILES", (resources / "vulkan/MoltenVK_icd.json").string());
    unsetenv("VK_ICD_FILENAMES");
    setEnvironment("ALIEN_FFMPEG", (macos / "ffmpeg").string());
    setenv("MallocLargeCache", "0", 0);
    if (std::filesystem::exists(resources / "native-ray-tracing"))
    {
        unsetenv("ALIEN_COMPUTE_RAY_TRACING");
        setEnvironment("MVK_CONFIG_ENABLE_EXPERIMENTAL_RAY_TRACING", "1");
        setEnvironment("ALIEN_REQUIRE_HARDWARE_RAY_TRACING", "1");
    }
    else
    {
        unsetenv("MVK_CONFIG_ENABLE_EXPERIMENTAL_RAY_TRACING");
        unsetenv("ALIEN_REQUIRE_HARDWARE_RAY_TRACING");
        setEnvironment("ALIEN_COMPUTE_RAY_TRACING", "1");
    }
    if (readSystem<int>("kern.memorystatus_vm_pressure_level") != 1)
    {
        throw std::runtime_error("ALIEN was not started: system memory pressure is elevated");
    }
    auto initialSwap = readSystem<xsw_usage>("vm.swapusage").xsu_used;
    auto memoryLimit = MEMORY_LIMIT;
    if (auto configured = std::getenv("ALIEN_MACOS_MEMORY_GIB"))
    {
        std::size_t parsed = 0;
        auto gib = std::stod(configured, &parsed);
        if (parsed != std::strlen(configured) || !std::isfinite(gib) || gib <= 0 || gib > 16)
        {
            throw std::runtime_error("ALIEN_MACOS_MEMORY_GIB must be greater than zero and at most 16");
        }
        memoryLimit = uint64_t(gib * double(uint64_t(1) << 30));
    }
    auto cli = argc > 1 && std::strcmp(argv[1], "--cli") == 0;
    auto binary = (macos / (cli ? "alien-cli" : "alien-bin")).string();
    std::vector<std::string> arguments{binary};
    if (!cli)
    {
        arguments.emplace_back("--no-interop");
    }
    for (int i = cli ? 2 : 1; i < argc; ++i)
    {
        arguments.emplace_back(argv[i]);
    }
    std::vector<char*> pointers;
    for (auto& argument : arguments)
    {
        pointers.push_back(argument.data());
    }
    pointers.push_back(nullptr);
    posix_spawnattr_t attributes;
    posix_spawnattr_init(&attributes);
    posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&attributes, 0);
    pid_t child = 0;
    auto error = posix_spawn(&child, binary.c_str(), nullptr, &attributes, pointers.data(), environ);
    posix_spawnattr_destroy(&attributes);
    if (error != 0)
    {
        throw std::runtime_error(std::string("Cannot launch ALIEN: ") + std::strerror(error));
    }
    std::signal(SIGINT, receiveSignal);
    std::signal(SIGTERM, receiveSignal);
    uint64_t peak = 0;
    int status = 0;
    try
    {
        while (true)
        {
            auto result = waitpid(child, &status, WNOHANG);
            if (result == child)
            {
                break;
            }
            if (result < 0)
            {
                throw std::runtime_error("Cannot observe ALIEN exit status");
            }
            try
            {
                peak = std::max(peak, footprint(child));
            }
            catch (...)
            {
                if (waitpid(child, &status, WNOHANG) == child)
                {
                    break;
                }
                throw;
            }
            if (stopSignal != 0)
            {
                throw std::runtime_error("ALIEN received a shutdown signal");
            }
            if (readSystem<int>("kern.memorystatus_vm_pressure_level") != 1)
            {
                throw std::runtime_error("ALIEN stopped because system memory pressure became elevated");
            }
            if (peak > memoryLimit)
            {
                throw std::runtime_error("ALIEN stopped because its processes exceeded the memory limit");
            }
            if (readSystem<xsw_usage>("vm.swapusage").xsu_used > initialSwap + SWAP_GROWTH_LIMIT)
            {
                throw std::runtime_error("ALIEN stopped because system swap grew by more than 256 MiB");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    catch (...)
    {
        stopChild(child);
        throw;
    }
    log << "Owned process peak memory: " << double(peak) / (uint64_t(1) << 30) << " GiB\n";
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
catch (std::exception const& error)
{
    std::cerr << error.what() << '\n';
    auto batch = false;
    for (int i = 1; i < argc; ++i)
    {
        batch = batch || std::strcmp(argv[i], "--cli") == 0 || std::strcmp(argv[i], "--package-smoke-test") == 0;
    }
    if (!batch)
    {
        auto message = CFStringCreateWithCString(nullptr, error.what(), kCFStringEncodingUTF8);
        CFUserNotificationDisplayAlert(0, kCFUserNotificationStopAlertLevel, nullptr, nullptr, nullptr,
            CFSTR("ALIEN could not continue"), message, CFSTR("OK"), nullptr, nullptr, nullptr);
        CFRelease(message);
    }
    return 1;
}

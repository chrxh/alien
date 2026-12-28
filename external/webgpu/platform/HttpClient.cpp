#include <cpp-httplib/httplib.h>

#include <chrono>
#include <cstdlib>
#include <map>
#include <random>
#include <cctype>
#include <format>

#include <emscripten.h>

#include "Threads.h"

// clang-format off
// Returns the status or 0 if the server cannot be reached. The page can redirect the requests, for instance to a proxy.
// Browsers do not tell the progress of an upload, therefore the limit for it assumes at least 50 bytes per millisecond.
EM_ASYNC_JS(int, http_send, (char const* url, char const* method, char const* contentType, void const* body, size_t bodySize, double timeoutInMilliseconds, void** result, size_t* resultSize), {
    const controller = new AbortController();
    let timer = 0;
    const restartTimer = (duration) => {
        clearTimeout(timer);
        timer = setTimeout(() => controller.abort(), duration);
    };
    try {
        let address = UTF8ToString(url);
        address = Module["mapServerAddress"]?.(address) ?? address;
        const options = { method: UTF8ToString(method), signal: controller.signal };
        if (contentType) {
            options.headers = { "Content-Type": UTF8ToString(contentType) };
            options.body = HEAPU8.slice(body >>> 0, (body >>> 0) + (bodySize >>> 0));
        }
        restartTimer(timeoutInMilliseconds + (bodySize >>> 0) / 50);
        const response = await fetch(address, options);
        const reader = response.body?.getReader();
        const chunks = [];
        let size = 0;
        while (reader) {
            restartTimer(timeoutInMilliseconds);
            const chunk = await reader.read();
            if (chunk.done) {
                break;
            }
            chunks.push(chunk.value);
            size += chunk.value.length;
        }
        const pointer = _malloc(size + 1) >>> 0;
        if (pointer === 0) {
            throw new Error("Not enough memory for the response of the server");
        }
        let position = pointer;
        for (const chunk of chunks) {
            HEAPU8.set(chunk, position);
            position += chunk.length;
        }
        HEAPU32[(result >>> 0) / 4] = pointer;
        HEAPU32[(resultSize >>> 0) / 4] = size;
        return response.status;
    } catch (error) {
        console.warn(error);
        return 0;
    } finally {
        clearTimeout(timer);
    }
});
// clang-format on

namespace
{
    std::string encode(httplib::Params const& params)
    {
        std::string result;
        auto append = [&](std::string const& text) {
            for (auto character : text) {
                auto byte = static_cast<unsigned char>(character);
                if (std::isalnum(byte) || byte == '-' || byte == '_' || byte == '.' || byte == '~') {
                    result += character;
                } else {
                    result += std::format("%{:02X}", byte);
                }
            }
        };
        for (auto const& [name, value] : params) {
            if (!result.empty()) {
                result += '&';
            }
            append(name);
            result += '=';
            append(value);
        }
        return result;
    }

    std::string createBoundary()
    {
        std::random_device device;
        std::string result = "alien";
        for (int i = 0; i < 4; ++i) {
            result += std::format("{:08x}", device());
        }
        return result;
    }
}

httplib::Result httplib::Client::Get(std::string const& path, Params const& params, Headers const&)
{
    return send("GET", params.empty() ? path : path + "?" + encode(params), {}, {});
}

httplib::Result httplib::Client::Post(std::string const& path, Params const& params)
{
    return send("POST", path, "application/x-www-form-urlencoded", encode(params));
}

httplib::Result httplib::Client::Post(std::string const& path, MultipartFormDataItems const& items)
{
    auto boundary = createBoundary();
    std::string body;
    for (auto const& item : items) {
        body += std::format("--{}\r\nContent-Disposition: form-data; name=\"{}\"", boundary, item.name);
        if (!item.filename.empty()) {
            body += std::format("; filename=\"{}\"", item.filename);
        }
        if (!item.content_type.empty()) {
            body += std::format("\r\nContent-Type: {}", item.content_type);
        }
        body += "\r\n\r\n";
        body += item.content;
        body += "\r\n";
    }
    body += std::format("--{}--\r\n", boundary);
    return send("POST", path, "multipart/form-data; boundary=" + boundary, body);
}

httplib::Result httplib::Client::send(char const* method, std::string const& path, std::string const& contentType, std::string const& body)
{
    // Browsers do not tell whether a request has reached the server. Without the pause, the retries of a rejected request would flood it.
    auto constexpr PauseAfterFailure = std::chrono::seconds(10);
    static std::map<std::string, std::chrono::steady_clock::time_point> failures;
    auto endpoint = path.substr(0, path.find('?'));
    if (auto failure = failures.find(endpoint); failure != failures.end() && std::chrono::steady_clock::now() - failure->second < PauseAfterFailure) {
        return {};
    }

    void* data = nullptr;
    size_t size = 0;
    auto status = 0;
    auto url = _address + path;
    webgpu::suspend([&] {
        status = http_send(
            url.c_str(),
            method,
            contentType.empty() ? nullptr : contentType.c_str(),
            body.data(),
            body.size(),
            static_cast<double>(_timeout.count()),
            &data,
            &size);
    });
    if (status == 0) {
        failures.insert_or_assign(endpoint, std::chrono::steady_clock::now());
        return {};
    }
    failures.erase(endpoint);
    Response response{.status = status, .body = std::string(static_cast<char const*>(data), size)};
    std::free(data);
    return response;
}

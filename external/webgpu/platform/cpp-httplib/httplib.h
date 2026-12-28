#pragma once

#include <sys/socket.h>

#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

// Part of the interface of cpp-httplib that ALIEN uses, on top of the fetch function of the browser. The browser takes care of the certificates
// and of redirects. A page cannot accept connections, therefore starting a server always fails.
using socket_t = int;

namespace httplib
{
    using Params = std::multimap<std::string, std::string>;
    using Headers = std::multimap<std::string, std::string>;

    struct MultipartFormData
    {
        std::string name;
        std::string content;
        std::string filename;
        std::string content_type;
    };
    using MultipartFormDataItems = std::vector<MultipartFormData>;

    struct Request
    {
        std::string body;

        bool has_header(std::string const&) const { return false; }
        std::string get_header_value(std::string const&) const { return {}; }
    };

    struct Response
    {
        int status = -1;
        std::string body;

        void set_header(std::string const&, std::string const&) {}
        void set_content(std::string const& content, std::string const&) { body = content; }
    };

    class Result
    {
    public:
        Result() = default;
        Result(Response&& response)
            : _response(std::move(response))
        {}

        operator bool() const { return _response.has_value(); }
        Response const* operator->() const { return &*_response; }
        Response const& operator*() const { return *_response; }

    private:
        std::optional<Response> _response;
    };

    class Client
    {
    public:
        explicit Client(std::string const& address)
            : _address(address)
        {}

        void set_ca_cert_path(char const*) {}
        void enable_server_certificate_verification(bool) {}
        void set_follow_location(bool) {}
        void set_connection_timeout(std::chrono::seconds const&) {}
        void set_read_timeout(std::chrono::seconds const& value) { _timeout = value; }
        void set_write_timeout(std::chrono::seconds const&) {}

        Result Get(std::string const& path, Params const& params = {}, Headers const& = {});
        Result Post(std::string const& path, Params const& params);
        Result Post(std::string const& path, MultipartFormDataItems const& items);

    private:
        Result send(char const* method, std::string const& path, std::string const& contentType, std::string const& body);

        std::string _address;
        std::chrono::milliseconds _timeout = std::chrono::seconds(300);
    };

    class Server
    {
    public:
        using Handler = std::function<void(Request const&, Response&)>;

        void set_socket_options(std::function<void(socket_t)> const&) {}
        void set_keep_alive_max_count(size_t) {}
        void set_keep_alive_timeout(time_t) {}
        void Get(std::string const&, Handler const&) {}
        void Post(std::string const&, Handler const&) {}
        void Delete(std::string const&, Handler const&) {}
        bool bind_to_port(std::string const&, int) { return false; }
        int bind_to_any_port(std::string const&) { return -1; }
        bool listen_after_bind() { return false; }
        bool is_running() const { return false; }
        void stop() {}
    };
}

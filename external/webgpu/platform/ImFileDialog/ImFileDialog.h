#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

// Part of the interface of ImFileDialog that ALIEN uses. Files are opened with the file dialog of the browser. Saved files are written to
// the virtual file system and then offered as download.
namespace ifd
{
    class FileDialog
    {
    public:
        static FileDialog& Instance();

        bool Open(std::string const& key, std::string const& title, std::string const& filter, bool isMultiselect = false, std::string const& startingDir = "");
        bool Save(std::string const& key, std::string const& title, std::string const& filter, std::string const& startingDir = "");

        // Has to be called in each frame
        bool IsDone(std::string const& key, float contentScale = 1.0f);

        bool HasResult() const { return !_result.empty(); }
        std::filesystem::path const& GetResult() const { return _result.front(); }
        void Close();

        std::function<void*(uint8_t*, int, int, char)> CreateTexture;
        std::function<void(void*)> DeleteTexture;

    private:
        FileDialog();
        ~FileDialog();

        enum class State
        {
            Closed,
            Opening,
            Saving,
            Done,
        };
        State _state = State::Closed;
        std::string _key;
        std::string _title;
        std::string _extension;
        char _filename[256] = {};
        std::vector<std::filesystem::path> _result;
    };
}

#include "ImFileDialog.h"

#include <cstdio>

#include <emscripten.h>

#include <imgui.h>

// ALIEN takes this library from ImFileDialog
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

EM_JS_DEPS(file_dialog, "$FS,$UTF8ToString,$stringToNewUTF8");

// clang-format off
EM_JS(void, file_dialog_open, (char const* directory, char const* extensions), {
    const folder = UTF8ToString(directory);
    const input = document.createElement("input");
    input.type = "file";
    input.accept = UTF8ToString(extensions);
    const state = Module.alienOpenedFile = { done: false, path: "" };
    input.oncancel = () => state.done = true;
    input.onchange = async () => {
        try {
            const file = input.files[0];
            const content = new Uint8Array(await file.arrayBuffer());
            for (const name of FS.readdir(folder)) {
                if (FS.isFile(FS.stat(folder + "/" + name).mode)) {
                    FS.unlink(folder + "/" + name);
                }
            }
            FS.writeFile(folder + "/" + file.name, content);
            state.path = folder + "/" + file.name;
        } catch (error) {
            console.warn(error);
            Module.showNotice?.("The file could not be read.");
        }
        state.done = true;
    };
    input.click();
});

// Returns nullptr while the dialog is open and an empty string if it has been cancelled
EM_JS(char*, file_dialog_get_result, (), {
    return Module.alienOpenedFile.done ? stringToNewUTF8(Module.alienOpenedFile.path) : 0;
});

// Moves the files that have been written since the last call to the downloads of the browser
EM_JS(void, file_dialog_download, (char const* directory), {
    const folder = UTF8ToString(directory);
    for (const name of FS.readdir(folder)) {
        const path = folder + "/" + name;
        const status = FS.stat(path);
        if (!FS.isFile(status.mode) || status.size === 0 || FS.streams.some(stream => stream?.path === path)) {
            continue;
        }
        const link = document.createElement("a");
        link.href = URL.createObjectURL(new Blob([FS.readFile(path)]));
        link.download = name;
        link.click();
        FS.unlink(path);
        setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    }
});
// clang-format on

namespace
{
    char const* const UploadDirectory = "/uploads";
    char const* const DownloadDirectory = "/downloads";

    // The filters have the form "Simulation file (*.sim){.sim},.*"
    std::string parseExtensions(std::string const& filter)
    {
        auto start = filter.find('{');
        auto end = filter.find('}', start);
        return start == std::string::npos || end == std::string::npos ? std::string() : filter.substr(start + 1, end - start - 1);
    }
}

ifd::FileDialog& ifd::FileDialog::Instance()
{
    static FileDialog instance;
    return instance;
}

ifd::FileDialog::FileDialog()
{
    std::filesystem::create_directories(UploadDirectory);
    std::filesystem::create_directories(DownloadDirectory);
}

bool ifd::FileDialog::Open(std::string const& key, std::string const&, std::string const& filter, bool, std::string const&)
{
    _key = key;
    _state = State::Opening;
    _result.clear();

    // Browsers only know simple extensions
    auto extensions = parseExtensions(filter);
    if (auto lastExtension = extensions.rfind('.'); lastExtension != std::string::npos) {
        extensions = extensions.substr(lastExtension);
    }
    file_dialog_open(UploadDirectory, extensions.c_str());
    return true;
}

bool ifd::FileDialog::Save(std::string const& key, std::string const& title, std::string const& filter, std::string const&)
{
    _key = key;
    _title = title;
    _state = State::Saving;
    _result.clear();
    auto extensions = parseExtensions(filter);
    _extension = extensions.substr(0, extensions.find(','));
    std::snprintf(_filename, sizeof(_filename), "untitled");
    return true;
}

bool ifd::FileDialog::IsDone(std::string const& key, float contentScale)
{
    file_dialog_download(DownloadDirectory);

    if (key != _key) {
        return false;
    }
    if (_state == State::Opening) {
        if (auto path = file_dialog_get_result()) {
            if (*path != '\0') {
                _result.emplace_back(path);
            }
            std::free(path);
            _state = State::Done;
        }
    }
    if (_state == State::Saving) {
        ImGui::OpenPopup(_title.c_str());
        ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, {0.5f, 0.5f});
        if (ImGui::BeginPopupModal(_title.c_str(), nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            if (ImGui::IsWindowAppearing()) {
                ImGui::SetKeyboardFocusHere();
            }
            ImGui::SetNextItemWidth(300.0f * contentScale);
            auto confirmed = ImGui::InputText("File name", _filename, sizeof(_filename), ImGuiInputTextFlags_EnterReturnsTrue);
            ImGui::BeginDisabled(_filename[0] == '\0');
            confirmed |= ImGui::Button("OK");
            ImGui::EndDisabled();
            ImGui::SameLine();
            auto cancelled = ImGui::Button("Cancel");
            if (confirmed && _filename[0] != '\0') {
                auto name = std::filesystem::path(_filename).filename().string();
                if (!name.ends_with(_extension)) {
                    name += _extension;
                }
                _result.emplace_back(std::filesystem::path(DownloadDirectory) / name);
            }
            if (HasResult() || cancelled) {
                _state = State::Done;
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
    }
    return _state == State::Done;
}

void ifd::FileDialog::Close()
{
    _state = State::Closed;
}

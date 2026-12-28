#include <cstdlib>

#include <emscripten.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

/************************************************************************/
/* Replacements for functions of Emscripten's GLFW that are missing or  */
/* not suited for a canvas that always fills the page, see WebGpu.cmake.*/
/* One unit of the window corresponds to one pixel of the screen.       */
/************************************************************************/
EM_JS_DEPS(glfw_replacements, "$GLFW,$UTF8ToString,$stringToNewUTF8");

// clang-format off
EM_JS(void, glfw_get_page_size, (int* width, int* height), {
    HEAP32[(width >>> 0) / 4] = Math.max(1, Math.round(window.innerWidth * devicePixelRatio));
    HEAP32[(height >>> 0) / 4] = Math.max(1, Math.round(window.innerHeight * devicePixelRatio));
});

EM_JS(GLFWwindow*, glfw_create_window, (int width, int height), {
    // The original function assumes that the full screen has the size of the screen in CSS pixels
    GLFW.onCanvasResize = (width, height) => {
        const window = GLFW.active;
        if (window && (window.width !== width || window.height !== height)) {
            window.width = window.framebufferWidth = width;
            window.height = window.framebufferHeight = height;
            GLFW.onWindowSizeChanged();
            GLFW.onFramebufferSizeChanged();
        }
    };
    // Mouse buttons can also be released outside the page
    Module.canvas.addEventListener("pointerdown", (event) => Module.canvas.setPointerCapture(event.pointerId));
    return GLFW.createWindow(width, height, 0, 0, 0);
});

EM_JS(void, glfw_set_window_size, (GLFWwindow* window, int width, int height), {
    GLFW.setWindowSize(window, width, height);
});

EM_JS(void, glfw_report_window_size, (), {
    GLFW.onWindowSizeChanged();
    GLFW.onFramebufferSizeChanged();
});

EM_JS(void, glfw_set_full_screen, (int value), {
    if (value) {
        document.documentElement.requestFullscreen?.().catch(() => {});
    } else if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => {});
    }
});

EM_JS(int, glfw_is_full_screen, (), {
    return document.fullscreenElement ? 1 : 0;
});

EM_JS(void, glfw_set_cursor, (char const* name), {
    Module.canvas.style.cursor = UTF8ToString(name);
});

EM_JS(void, glfw_set_clipboard, (char const* text), {
    Module.alienClipboard = UTF8ToString(text);
    navigator.clipboard?.writeText(Module.alienClipboard).catch(() => {});
});

// The page provides the text that has been pasted last
EM_JS(char*, glfw_get_clipboard, (), {
    return stringToNewUTF8(Module.alienClipboard ?? "");
});
// clang-format on

namespace
{
    char const* toCursorName(int shape)
    {
        switch (shape) {
        case GLFW_IBEAM_CURSOR:
            return "text";
        case GLFW_CROSSHAIR_CURSOR:
            return "crosshair";
        case GLFW_HAND_CURSOR:
            return "pointer";
        case GLFW_HRESIZE_CURSOR:
            return "ew-resize";
        case GLFW_VRESIZE_CURSOR:
            return "ns-resize";
        default:
            return "default";
        }
    }
}

extern "C" {
GLFWwindow* __wrap_glfwCreateWindow(int, int, char const*, GLFWmonitor*, GLFWwindow*)
{
    int width, height;
    glfw_get_page_size(&width, &height);
    return glfw_create_window(width, height);
}

void __wrap_glfwSetWindowSize(GLFWwindow* window, int, int)
{
    int width, height;
    glfw_get_page_size(&width, &height);
    glfw_set_window_size(window, width, height);
}

// The program assumes its settings for the size of the window so far
void __wrap_glfwShowWindow(GLFWwindow*)
{
    glfw_report_window_size();
}

GLFWvidmode const* __wrap_glfwGetVideoMode(GLFWmonitor*)
{
    static GLFWvidmode result{.redBits = 8, .greenBits = 8, .blueBits = 8, .refreshRate = 60};
    glfw_get_page_size(&result.width, &result.height);
    return &result;
}

void __wrap_glfwSetWindowMonitor(GLFWwindow*, GLFWmonitor* monitor, int, int, int, int, int)
{
    glfw_set_full_screen(monitor != nullptr);
}

GLFWmonitor* __wrap_glfwGetWindowMonitor(GLFWwindow*)
{
    return glfw_is_full_screen() ? glfwGetPrimaryMonitor() : nullptr;
}

GLFWcursor* __wrap_glfwCreateStandardCursor(int shape)
{
    return reinterpret_cast<GLFWcursor*>(const_cast<char*>(toCursorName(shape)));
}

void __wrap_glfwSetCursor(GLFWwindow*, GLFWcursor* cursor)
{
    glfw_set_cursor(cursor ? reinterpret_cast<char const*>(cursor) : "default");
}

void __wrap_glfwSetInputMode(GLFWwindow*, int mode, int value)
{
    if (mode == GLFW_CURSOR && value == GLFW_CURSOR_HIDDEN) {
        glfw_set_cursor("none");
    }
}

void __wrap_glfwSetClipboardString(GLFWwindow*, char const* text)
{
    glfw_set_clipboard(text);
}

char const* __wrap_glfwGetClipboardString(GLFWwindow*)
{
    static char* text = nullptr;
    std::free(text);
    text = glfw_get_clipboard();
    return text;
}
}

@echo off
rem Build ALIEN on Windows using the fast "Ninja Multi-Config" preset.
rem
rem This compiles all CUDA translation units in parallel and is considerably
rem faster than the default Visual Studio generator (which builds the CUDA
rem libraries one project after another).
rem
rem The script sets up the MSVC build environment automatically, so it can be run
rem from any prompt (PowerShell or cmd). An identical copy lives in the repository
rem root and in scripts\; either can be run directly:
rem
rem     build-windows-ninja.bat            (Release, default, all cores)
rem     build-windows-ninja.bat Debug
rem
rem An optional numeric argument caps the number of parallel build jobs. Without
rem it Ninja uses all available cores. Automated callers (e.g. a Claude agent)
rem should pass half the core count to keep the machine responsive:
rem
rem     build-windows-ninja.bat 16         (Release, 16 jobs)
rem     build-windows-ninja.bat Debug 16   (Debug, 16 jobs)
rem
rem There are two separate build trees. An IDE that opens this folder configures
rem the "ninja" preset into build-ninja and caches its model of that tree (Visual
rem Studio does so under .vs). A build from the outside regenerates that tree and
rem invalidates the cache, after which the IDE fails to build until .vs is deleted
rem and it is restarted. Automated builds therefore go to build-agent instead:
rem
rem     build-windows-ninja.bat ide        (into build-ninja, the IDE tree)
rem     build-windows-ninja.bat agent      (into build-agent)
rem
rem Without an argument the IDE tree is used, except when CLAUDECODE is set -- a
rem Claude Code agent builds into build-agent automatically. ALIEN_BUILD_TREE=ide
rem or agent overrides the default; an explicit argument wins over both.
rem
setlocal enabledelayedexpansion

rem Change to the repository root (this script may sit in the root or in scripts\).
cd /d "%~dp0"
if not exist "CMakePresets.json" cd ..

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo [build] Could not find vswhere.exe. Is Visual Studio installed?
    exit /b 1
)

set "VSINSTALL="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%i"
if not defined VSINSTALL (
    echo [build] Could not find a Visual Studio installation with the C++ toolset.
    exit /b 1
)

call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1

rem Put the Ninja that ships with the "C++ CMake tools" VS component on PATH.
set "VSNINJA=%VSINSTALL%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
if exist "%VSNINJA%\ninja.exe" set "PATH=%VSNINJA%;%PATH%"
where ninja >nul 2>nul || (
    echo [build] Ninja was not found. Install the "C++ CMake tools for Windows"
    echo [build] Visual Studio component, or put ninja.exe on PATH.
    exit /b 1
)

rem Prefer the CMake that ships with Visual Studio: it matches the installed MSVC
rem toolset. An older CMake on PATH can fail the Ninja generate step with
rem "No known features for CXX compiler MSVC" when the MSVC toolset is newer.
set "VSCMAKE=%VSINSTALL%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
if exist "%VSCMAKE%\cmake.exe" set "PATH=%VSCMAKE%;%PATH%"

rem Parse arguments in any order: "Debug"/"Release" selects the config,
rem "ide"/"agent" selects the build tree, a numeric argument caps the parallel build
rem jobs (default: all cores).
set "CONFIG=Release"
set "JOBS="
set "TREE_ARG="
:parseargs
if "%~1"=="" goto :doneargs
if /i "%~1"=="Debug" set "CONFIG=Debug"
if /i "%~1"=="Release" set "CONFIG=Release"
if /i "%~1"=="ide" set "TREE_ARG=ide"
if /i "%~1"=="agent" set "TREE_ARG=agent"
echo %~1| findstr /r "^[1-9][0-9]*$" >nul && set "JOBS=%~1"
shift
goto :parseargs
:doneargs

rem Select the build tree: an explicit argument beats ALIEN_BUILD_TREE, which
rem beats the automatic choice (agent under Claude Code, otherwise the IDE tree).
set "TREE=ide"
if "%CLAUDECODE%"=="1" set "TREE=agent"
if /i "%ALIEN_BUILD_TREE%"=="ide" set "TREE=ide"
if /i "%ALIEN_BUILD_TREE%"=="agent" set "TREE=agent"
if defined TREE_ARG set "TREE=%TREE_ARG%"

if /i "%TREE%"=="agent" (
    set "CONFIGURE_PRESET=ninja-agent"
    set "PRESET_PREFIX=ninja-agent"
    set "OUTDIR=build-agent"
) else (
    set "CONFIGURE_PRESET=ninja"
    set "PRESET_PREFIX=ninja"
    set "OUTDIR=build-ninja"
)
if /i "%CONFIG%"=="Debug" (set "BUILD_PRESET=!PRESET_PREFIX!-debug") else (set "BUILD_PRESET=!PRESET_PREFIX!-release")
echo [build] Building into !OUTDIR! ^(%TREE% tree^).
cmake --preset !CONFIGURE_PRESET! || exit /b 1
if defined JOBS (
    echo [build] Limiting build to %JOBS% parallel jobs.
    cmake --build --preset %BUILD_PRESET% -j %JOBS% || exit /b 1
) else (
    cmake --build --preset %BUILD_PRESET% || exit /b 1
)

echo [build] Done. Executables are under !OUTDIR!\Release ^(or !OUTDIR!\Debug^).
#include "RecorderController.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>

#include <boost/property_tree/json_parser.hpp>

#include <Base/GlobalSettings.h>
#include <Base/JsonParser.h>
#include <Base/LoggingService.h>

#include <Engine/Interface/SimulationFacade.h>

#include <Rendering/Interface/RenderingFacade.h>

#include <Video/VideoWriter.h>

#include "GenericMessageDialog.h"
#include "OverlayController.h"
#include "PictureGuiService.h"
#include "Viewport.h"

namespace
{
    // At high time-lapse factors, the time steps between two frames of a video are distributed over several rendered frames, so that the user
    // interface stays responsive
    auto constexpr TargetTimestepDurationPerFrame = 0.1;

    // The rendering can lag a few frames behind a sudden change of the view, e.g. when the camera jumps to the start of the path. A frame of the
    // video is therefore only captured once its view has been rendered before, at the start several times.
    auto constexpr NumViewRenderingsAtStart = 10;

    // Like the overlay messages, the time-lapse and the zoom are shown in the monospace font, here in the lower right corner of the view and the
    // video. The size is relative to their height.
    auto constexpr LabelFontSize = 0.0225f;
    auto constexpr LabelMargin = 0.025f;

    // Small factors get more decimals, e.g. 0.25x, 2.5x and 25x. The decision uses the rounded factor, so that 0.999 is shown as 1.0x.
    std::string formatFactor(float factor)
    {
        if (std::round(factor * 100.0f) < 100.0f) {
            return std::format("{:.2f}x", factor);
        }
        if (std::round(factor * 10.0f) < 100.0f) {
            return std::format("{:.1f}x", factor);
        }
        return std::format("{:.0f}x", factor);
    }

    // In the monospace font, the values of both lines start at the same position. They are padded to the width of a factor below 1, so that
    // the label keeps its position while they change.
    std::string formatLabel(CameraState const& state)
    {
        return std::format("temporal: {:<5}\nspatial:  {:<5}", formatFactor(state.timeLapse), formatFactor(state.zoom));
    }

    // The resolution of the video is fixed when the recording starts, while the view might have changed since then
    PictureData fitToResolution(PictureData&& picture, IntVector2D const& resolution)
    {
        auto isCroppable = picture.resolution.x >= resolution.x && picture.resolution.y >= resolution.y && picture.resolution.x <= resolution.x + 1
            && picture.resolution.y <= resolution.y + 1;
        if (!isCroppable) {
            picture = PictureGuiService::get().scale(picture, resolution);
        }
        if (picture.resolution == resolution) {
            return std::move(picture);
        }

        // An odd view size loses its last column or row since the video needs an even width and height
        PictureData result{.resolution = resolution};
        auto rowSize = static_cast<size_t>(resolution.x) * PictureData::NumChannels;
        auto pictureRowSize = static_cast<size_t>(picture.resolution.x) * PictureData::NumChannels;
        result.pixels.reserve(rowSize * resolution.y);
        for (int row = 0; row < resolution.y; ++row) {
            auto rowStart = picture.pixels.begin() + row * pictureRowSize;
            result.pixels.insert(result.pixels.end(), rowStart, rowStart + rowSize);
        }
        return result;
    }

    // Content of a camera flight file
    struct CameraFlight
    {
        std::vector<CameraWaypoint> waypoints;
        float smoothing = RecorderController::DefaultSmoothing;
        int fps = RecorderController::DefaultFps;
        int resolutionPreset = RecorderController::DefaultResolutionPreset;
        int bitRate = RecorderController::DefaultBitRate;
        int timestepsPerSecond = RecorderController::DefaultTimestepsPerSecond;
        bool timeLapseAndZoomShown = RecorderController::DefaultTimeLapseAndZoomShown;
        bool simulationStartedWithFlight = RecorderController::DefaultSimulationStartedWithFlight;
    };

    void encodeDecode(boost::property_tree::ptree& tree, CameraWaypoint& waypoint, ParserTask task)
    {
        CameraWaypoint defaultWaypoint;
        JsonParser::encodeDecode(tree, waypoint.center.x, defaultWaypoint.center.x, "center x", task);
        JsonParser::encodeDecode(tree, waypoint.center.y, defaultWaypoint.center.y, "center y", task);
        JsonParser::encodeDecode(tree, waypoint.zoom, defaultWaypoint.zoom, "zoom", task);
        JsonParser::encodeDecode(tree, waypoint.duration, defaultWaypoint.duration, "duration", task);
        JsonParser::encodeDecode(tree, waypoint.timeLapse, defaultWaypoint.timeLapse, "time-lapse", task);
    }

    // The waypoints are stored as array. Decoding a file without them throws, since it is not a camera flight.
    void encodeDecode(boost::property_tree::ptree& tree, CameraFlight& flight, ParserTask task)
    {
        CameraFlight defaultFlight;
        JsonParser::encodeDecode(tree, flight.smoothing, defaultFlight.smoothing, "smoothing", task);
        JsonParser::encodeDecode(tree, flight.fps, defaultFlight.fps, "frames per second", task);
        JsonParser::encodeDecode(tree, flight.resolutionPreset, defaultFlight.resolutionPreset, "resolution preset", task);
        JsonParser::encodeDecode(tree, flight.bitRate, defaultFlight.bitRate, "bit rate", task);
        JsonParser::encodeDecode(tree, flight.timestepsPerSecond, defaultFlight.timestepsPerSecond, "time steps per second at 1x", task);
        JsonParser::encodeDecode(tree, flight.timeLapseAndZoomShown, defaultFlight.timeLapseAndZoomShown, "show time-lapse and zoom", task);
        JsonParser::encodeDecode(tree, flight.simulationStartedWithFlight, defaultFlight.simulationStartedWithFlight, "run simulation during flight", task);

        if (task == ParserTask::Encode) {
            boost::property_tree::ptree waypointsTree;
            for (auto& waypoint : flight.waypoints) {
                boost::property_tree::ptree waypointTree;
                encodeDecode(waypointTree, waypoint, task);
                waypointsTree.push_back(std::make_pair(std::string(), waypointTree));
            }
            tree.push_back(std::make_pair("waypoints", waypointsTree));
        } else {
            flight.waypoints.clear();
            for (auto& [key, waypointTree] : tree.get_child("waypoints")) {
                CameraWaypoint waypoint;
                encodeDecode(waypointTree, waypoint, task);
                flight.waypoints.emplace_back(waypoint);
            }
        }
    }
}

std::vector<CameraWaypoint> const& RecorderController::getWaypoints() const
{
    return _waypoints;
}

void RecorderController::setWaypoints(std::vector<CameraWaypoint> const& waypoints)
{
    _waypoints = waypoints;
    for (auto& waypoint : _waypoints) {
        waypoint.zoom = std::clamp(waypoint.zoom, Viewport::MinZoomFactor, Viewport::MaxZoomFactor);
        waypoint.duration = std::clamp(waypoint.duration, CameraPath::MinDuration, MaxDuration);
        waypoint.timeLapse = std::clamp(waypoint.timeLapse, MinTimeLapse, MaxTimeLapse);
    }

    // The playback needs a path, while the recording works with its own copy of it
    if (_waypoints.size() < 2 && _playback) {
        finishPlayback();
    }
}

float RecorderController::getSmoothing() const
{
    return _smoothing;
}

void RecorderController::setSmoothing(float value)
{
    _smoothing = std::max(0.0f, value);
}

int RecorderController::getFps() const
{
    return _fps;
}

void RecorderController::setFps(int value)
{
    _fps = std::clamp(value, 1, 240);
}

int RecorderController::getResolutionPreset() const
{
    return _resolutionPreset;
}

void RecorderController::setResolutionPreset(int value)
{
    _resolutionPreset = std::clamp(value, 0, 2);
}

int RecorderController::getBitRate() const
{
    return _bitRate;
}

void RecorderController::setBitRate(int value)
{
    _bitRate = std::clamp(value, 1, 1000);
}

int RecorderController::getTimestepsPerSecond() const
{
    return _timestepsPerSecond;
}

void RecorderController::setTimestepsPerSecond(int value)
{
    _timestepsPerSecond = std::clamp(value, 1, 100000);
}

bool RecorderController::isTimeLapseAndZoomShown() const
{
    return _timeLapseAndZoomShown;
}

void RecorderController::setTimeLapseAndZoomShown(bool value)
{
    _timeLapseAndZoomShown = value;
}

bool RecorderController::isSimulationStartedWithFlight() const
{
    return _simulationStartedWithFlight;
}

void RecorderController::setSimulationStartedWithFlight(bool value)
{
    _simulationStartedWithFlight = value;
}

bool RecorderController::saveFlight(std::filesystem::path const& filename) const
{
    CameraFlight flight{
        .waypoints = _waypoints,
        .smoothing = _smoothing,
        .fps = _fps,
        .resolutionPreset = _resolutionPreset,
        .bitRate = _bitRate,
        .timestepsPerSecond = _timestepsPerSecond,
        .timeLapseAndZoomShown = _timeLapseAndZoomShown,
        .simulationStartedWithFlight = _simulationStartedWithFlight,
    };
    try {
        boost::property_tree::ptree tree;
        encodeDecode(tree, flight, ParserTask::Encode);
        std::ofstream stream(filename, std::ios::binary);
        if (!stream) {
            return false;
        }
        boost::property_tree::json_parser::write_json(stream, tree);
    } catch (...) {
        return false;
    }
    log(Priority::Important, "camera flight saved to " + filename.string());
    return true;
}

bool RecorderController::loadFlight(std::filesystem::path const& filename)
{
    CameraFlight flight;
    try {
        std::ifstream stream(filename, std::ios::binary);
        if (!stream) {
            return false;
        }
        boost::property_tree::ptree tree;
        boost::property_tree::read_json(stream, tree);
        encodeDecode(tree, flight, ParserTask::Decode);
    } catch (...) {
        return false;
    }
    log(Priority::Important, "camera flight loaded from " + filename.string());

    setWaypoints(flight.waypoints);
    setSmoothing(flight.smoothing);
    setFps(flight.fps);
    setResolutionPreset(flight.resolutionPreset);
    setBitRate(flight.bitRate);
    setTimestepsPerSecond(flight.timestepsPerSecond);
    setTimeLapseAndZoomShown(flight.timeLapseAndZoomShown);
    setSimulationStartedWithFlight(flight.simulationStartedWithFlight);
    return true;
}

CameraWaypoint RecorderController::createWaypointFromView() const
{
    return CameraWaypoint{.center = Viewport::get().getCenterInWorldPos(), .zoom = Viewport::get().getZoomFactor()};
}

void RecorderController::moveViewToWaypoint(CameraWaypoint const& waypoint) const
{
    applyCameraState(CameraState{.center = waypoint.center, .zoom = waypoint.zoom});
}

CameraPath RecorderController::createPath() const
{
    return CameraPath(_waypoints, _smoothing);
}

RecordingSchedule RecorderController::createRecordingSchedule() const
{
    return RecordingSchedule(createPath(), _fps, toDouble(_timestepsPerSecond));
}

bool RecorderController::isPlaying() const
{
    return _playback.has_value();
}

bool RecorderController::isRecording() const
{
    return _recording.has_value();
}

void RecorderController::startPlayback()
{
    stop();
    if (_waypoints.size() < 2) {
        return;
    }

    auto simulationFacade = _SimulationFacade::get();
    _playback = Playback{
        .start = std::chrono::steady_clock::now(),
        .simulationStarted = _simulationStartedWithFlight && !simulationFacade->isSimulationRunning(),
    };
    if (_playback->simulationStarted) {
        simulationFacade->runSimulation();
    }
    OverlayController::get().setStatus("Playing...");
}

void RecorderController::startRecording(std::filesystem::path const& filename)
{
    stop();
    if (_waypoints.size() < 2) {
        throw AlienException("The camera path needs at least two waypoints.");
    }

    // H.264 requires an even width and height
    auto viewSize = Viewport::get().getViewSize();
    auto scale = ImGui::GetIO().DisplayFramebufferScale;
    IntVector2D resolution{toInt(toFloat(viewSize.x) * scale.x) / 2 * 2, toInt(toFloat(viewSize.y) * scale.y) / 2 * 2};
    if (_resolutionPreset == 1)
    {
        resolution = {1920, 1080};
    }
    else if (_resolutionPreset == 2)
    {
        resolution = {3840, 2160};
    }
    auto videoWriter = std::make_shared<_VideoWriter>(filename, resolution, _fps, _bitRate * 1000000);

    auto simulationFacade = _SimulationFacade::get();
    _recording = Recording{
        .schedule = createRecordingSchedule(),
        .videoWriter = videoWriter,
        .filename = filename,
        .resolution = resolution,
        .viewSize = viewSize,
        .syncSimulationWithRendering = simulationFacade->isSyncSimulationWithRendering(),
        .syncSimulationWithRenderingRatio = simulationFacade->getSyncSimulationWithRenderingRatio(),
        .simulationStarted = _simulationStartedWithFlight && !simulationFacade->isSimulationRunning(),
    };

    // The simulation only advances by the time steps between the frames of the video
    simulationFacade->setSyncSimulationWithRendering(true);
    simulationFacade->setSyncSimulationWithRenderingRatio(0);
    if (_recording->simulationStarted) {
        simulationFacade->runSimulation();
    }
    OverlayController::get().setStatus("Recording...");
    log(Priority::Important, "recording of video " + filename.string() + " started");
}

void RecorderController::stop()
{
    if (_playback) {
        finishPlayback();
    }
    if (_recording) {
        finishRecording(true);
    }
}

std::optional<float> RecorderController::getPlaybackTime() const
{
    if (!_playback) {
        return std::nullopt;
    }
    return _playback->time;
}

std::optional<RecorderController::RecordingProgress> RecorderController::getRecordingProgress() const
{
    if (!_recording) {
        return std::nullopt;
    }
    return RecordingProgress{
        .frame = _recording->frame,
        .numFrames = _recording->schedule.getNumFrames(),
        .resolution = _recording->resolution,
        .viewSize = _recording->viewSize};
}

void RecorderController::processCamera()
{
    if (_recording) {
        processRecording();
    } else if (_playback) {
        processPlayback();
    }

    if (_timeLapseAndZoomShown) {
        if (_recording) {
            drawTimeLapseAndZoom(_recording->schedule.getCameraState(_recording->frame));
        } else if (_playback) {
            drawTimeLapseAndZoom(createPath().getState(_playback->time));
        }
    }
}

void RecorderController::init()
{
    auto& settings = GlobalSettings::get();
    setSmoothing(settings.getValue("controllers.recorder.smoothing", _smoothing));
    setFps(settings.getValue("controllers.recorder.fps", _fps));
    setResolutionPreset(settings.getValue("controllers.recorder.resolution preset", _resolutionPreset));
    setBitRate(settings.getValue("controllers.recorder.bit rate", _bitRate));
    setTimestepsPerSecond(settings.getValue("controllers.recorder.time steps per second", _timestepsPerSecond));
    setTimeLapseAndZoomShown(settings.getValue("controllers.recorder.show time-lapse and zoom", _timeLapseAndZoomShown));
    setSimulationStartedWithFlight(settings.getValue("controllers.recorder.start simulation", _simulationStartedWithFlight));

    std::vector<CameraWaypoint> waypoints;
    auto numWaypoints = settings.getValue("controllers.recorder.number of waypoints", 0);
    for (int index = 0; index < numWaypoints; ++index) {
        auto key = "controllers.recorder.waypoint " + std::to_string(index);
        CameraWaypoint waypoint;
        waypoint.center.x = settings.getValue(key + ".center x", waypoint.center.x);
        waypoint.center.y = settings.getValue(key + ".center y", waypoint.center.y);
        waypoint.zoom = settings.getValue(key + ".zoom", waypoint.zoom);
        waypoint.duration = settings.getValue(key + ".duration", waypoint.duration);
        waypoint.timeLapse = settings.getValue(key + ".time-lapse", waypoint.timeLapse);
        waypoints.emplace_back(waypoint);
    }
    setWaypoints(waypoints);
}

void RecorderController::shutdown()
{
    if (_playback) {
        finishPlayback();
    }
    if (_recording) {
        finishRecording(false);
    }

    auto& settings = GlobalSettings::get();
    settings.setValue("controllers.recorder.smoothing", _smoothing);
    settings.setValue("controllers.recorder.fps", _fps);
    settings.setValue("controllers.recorder.resolution preset", _resolutionPreset);
    settings.setValue("controllers.recorder.bit rate", _bitRate);
    settings.setValue("controllers.recorder.time steps per second", _timestepsPerSecond);
    settings.setValue("controllers.recorder.show time-lapse and zoom", _timeLapseAndZoomShown);
    settings.setValue("controllers.recorder.start simulation", _simulationStartedWithFlight);

    settings.setValue("controllers.recorder.number of waypoints", toInt(_waypoints.size()));
    for (int index = 0; index < toInt(_waypoints.size()); ++index) {
        auto key = "controllers.recorder.waypoint " + std::to_string(index);
        auto const& waypoint = _waypoints.at(index);
        settings.setValue(key + ".center x", waypoint.center.x);
        settings.setValue(key + ".center y", waypoint.center.y);
        settings.setValue(key + ".zoom", waypoint.zoom);
        settings.setValue(key + ".duration", waypoint.duration);
        settings.setValue(key + ".time-lapse", waypoint.timeLapse);
    }
}

void RecorderController::processPlayback()
{
    if (_waypoints.size() < 2) {
        stop();
        return;
    }
    auto path = createPath();
    auto time = std::chrono::duration<float>(std::chrono::steady_clock::now() - _playback->start).count();
    if (time >= path.getDuration()) {
        applyCameraState(path.getState(path.getDuration()));
        stop();
        return;
    }
    _playback->time = time;
    applyCameraState(path.getState(time));
}

void RecorderController::finishPlayback()
{
    if (_playback->simulationStarted) {
        _SimulationFacade::get()->pauseSimulation();
    }
    _playback.reset();
    OverlayController::get().setStatus(std::nullopt);
}

void RecorderController::processRecording()
{
    auto& recording = *_recording;
    if (recording.videoWriter->getError()) {
        finishRecording(true);
        return;
    }

    if (recording.captureRequested) {
        std::optional<PictureData> picture;
        try
        {
            picture = _RenderingFacade::get()->fetchCapturedSimulationFrame();
        }
        catch (std::exception const& exception)
        {
            auto message = std::string(exception.what());
            finishRecording(false);
            GenericMessageDialog::get().information("Record video", message);
            return;
        }
        if (picture) {
            recording.captureRequested = false;
            auto frame = fitToResolution(std::move(*picture), recording.resolution);
            if (_timeLapseAndZoomShown) {
                drawTimeLapseAndZoom(frame);
            }
            recording.videoWriter->addFrame(RgbImage{.width = frame.resolution.x, .height = frame.resolution.y, .pixels = std::move(frame.pixels)});
            recording.pendingTimesteps = recording.schedule.getTimestepsAfterFrame(recording.frame);
            ++recording.frame;
            if (recording.frame == recording.schedule.getNumFrames()) {
                finishRecording(true);
                return;
            }
        }
    }

    // The simulation only advances by the time steps between the frames of the video
    auto simulationFacade = _SimulationFacade::get();
    simulationFacade->setSyncSimulationWithRendering(true);
    simulationFacade->setSyncSimulationWithRenderingRatio(0);

    calcTimestepsForRecording();
    if (recording.pendingTimesteps > 0) {
        return;
    }

    applyCameraState(recording.schedule.getCameraState(recording.frame));
    if (!recording.captureRequested) {
        _RenderingFacade::get()->captureSimulationFrame(recording.frame == 0 ? NumViewRenderingsAtStart : 1);
        recording.captureRequested = true;
    }
}

void RecorderController::calcTimestepsForRecording()
{
    auto& recording = *_recording;
    if (recording.pendingTimesteps == 0) {
        return;
    }

    // A paused simulation stays as it is in the video
    auto simulationFacade = _SimulationFacade::get();
    if (!simulationFacade->isSimulationRunning()) {
        recording.pendingTimesteps = 0;
        return;
    }

    auto timesteps = std::min(recording.pendingTimesteps, recording.maxTimestepsPerFrame);
    auto startTimepoint = std::chrono::steady_clock::now();
    simulationFacade->calcTimesteps(timesteps);
    auto duration = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTimepoint).count();
    recording.pendingTimesteps -= timesteps;

    if (timesteps == recording.maxTimestepsPerFrame) {
        auto suitableTimesteps = TargetTimestepDurationPerFrame * toDouble(timesteps) / std::max(duration, 1.0e-6);
        auto limitedTimesteps = std::clamp(suitableTimesteps, toDouble(timesteps) / 2, toDouble(timesteps) * 2);
        recording.maxTimestepsPerFrame = std::max(uint64_t{1}, static_cast<uint64_t>(limitedTimesteps));
    }
}

void RecorderController::finishRecording(bool reportResult)
{
    auto recording = std::move(*_recording);
    _recording.reset();
    OverlayController::get().setStatus(std::nullopt);

    // The simulation is paused before the synchronization is restored, so that it does not advance beyond the last frame
    auto simulationFacade = _SimulationFacade::get();
    if (recording.simulationStarted) {
        simulationFacade->pauseSimulation();
    }
    simulationFacade->setSyncSimulationWithRendering(recording.syncSimulationWithRendering);
    simulationFacade->setSyncSimulationWithRenderingRatio(recording.syncSimulationWithRenderingRatio);

    if (recording.frame == 0) {
        recording.videoWriter->cancel();
        log(Priority::Important, "recording of video " + recording.filename.string() + " stopped before its first frame");
        return;
    }
    try {
        recording.videoWriter->finish();
        log(Priority::Important, "video " + recording.filename.string() + " recorded with " + std::to_string(recording.frame) + " frames");
        if (reportResult) {
            printOverlayMessage("Video saved as " + recording.filename.filename().string());
        }
    } catch (AlienException const& exception) {
        log(Priority::Important, std::string("video could not be recorded: ") + exception.what());
        if (reportResult) {
            GenericMessageDialog::get().information("Record video", std::string("The video could not be written.\n\n") + exception.what());
        }
    }
}

void RecorderController::applyCameraState(CameraState const& state) const
{
    Viewport::get().setCenterInWorldPos(state.center);
    Viewport::get().setZoomFactor(state.zoom);
}

void RecorderController::drawTimeLapseAndZoom(CameraState const& state) const
{
    auto viewport = ImGui::GetMainViewport();
    auto margin = viewport->Size.y * LabelMargin;
    PictureGuiService::get().drawOverlayText(
        ImGui::GetBackgroundDrawList(),
        formatLabel(state),
        viewport->Size.y * LabelFontSize,
        {viewport->Pos.x + viewport->Size.x - margin, viewport->Pos.y + viewport->Size.y - margin});
}

void RecorderController::drawTimeLapseAndZoom(PictureData& frame)
{
    auto& recording = *_recording;
    auto text = formatLabel(recording.schedule.getCameraState(recording.frame));
    auto height = toFloat(frame.resolution.y);
    if (!recording.label || recording.labelText != text) {
        recording.label = PictureGuiService::get().renderOverlayText(text, height * LabelFontSize);
        recording.labelText = text;
    }
    auto margin = toInt(height * LabelMargin);
    PictureGuiService::get().drawOverlayText(frame, *recording.label, {frame.resolution.x - margin, frame.resolution.y - margin});
}

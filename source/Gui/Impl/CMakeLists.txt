add_library(GuiImpl
    AboutDialog.cpp
    AboutDialog.h
    ActivateUserDialog.cpp
    ActivateUserDialog.h
    AlienDialog.cpp
    AlienDialog.h
    AlienGui.cpp
    AlienGui.h
    AlienWindow.cpp
    AlienWindow.h
    AutosaveDialog.cpp
    AutosaveDialog.h
    BrowserController.cpp
    BrowserController.h
    BrowserData.cpp
    BrowserData.h
    BrowserDetailsWidget.cpp
    BrowserDetailsWidget.h
    BrowserFolderBarWidget.cpp
    BrowserFolderBarWidget.h
    BrowserGalleryWidget.cpp
    BrowserGalleryWidget.h
    BrowserHelper.cpp
    BrowserHelper.h
    BrowserLoginBannerWidget.cpp
    BrowserLoginBannerWidget.h
    BrowserLoginHintWidget.cpp
    BrowserLoginHintWidget.h
    BrowserPictureCache.cpp
    BrowserPictureCache.h
    BrowserTableWidget.cpp
    BrowserTableWidget.h
    BrowserUserListWidget.cpp
    BrowserUserListWidget.h
    BrowserWindow.cpp
    BrowserWindow.h
    CellFunctionChannels.cpp
    CellFunctionChannels.h
    ChangeColorDialog.cpp
    ChangeColorDialog.h
    ColorMatrixDialog.cpp
    ColorMatrixDialog.h
    ConsoleModeController.cpp
    ConsoleModeController.h
    CreateUserDialog.cpp
    CreateUserDialog.h
    CreatorController.cpp
    CreatorController.h
    CreatorWidget.cpp
    CreatorWidget.h
    CreaturePreviewWidget.cpp
    CreaturePreviewWidget.h
    Definitions.h
    DelayedExecutionController.cpp
    DelayedExecutionController.h
    DeleteUserDialog.cpp
    DeleteUserDialog.h
    DisplaySettingsDialog.cpp
    DisplaySettingsDialog.h
    DocumentationWindow.cpp
    DocumentationWindow.h
    EditInteractionController.h
    EditorController.cpp
    EditorController.h
    EditorModel.cpp
    EditorModel.h
    EditorWidget.cpp
    EditorWidget.h
    EditSimulationDialog.cpp
    EditSimulationDialog.h
    EntityAttributeHelp.cpp
    EntityAttributeHelp.h
    ExitDialog.cpp
    ExitDialog.h
    FileTransferController.cpp
    FileTransferController.h
    ForceController.cpp
    ForceController.h
    FpsController.cpp
    FpsController.h
    GenericFileDialog.cpp
    GenericFileDialog.h
    GenericMessageDialog.cpp
    GenericMessageDialog.h
    GeneEditorWidget.cpp
    GeneEditorWidget.h
    GeneGraphWidget.cpp
    GeneGraphWidget.h
    GenomeEditorWidget.cpp
    GenomeEditorWidget.h
    GenomeEditorWindow.cpp
    GenomeEditorWindow.h
    GenomeIssueDescription.cpp
    GenomeIssueDescription.h
    GenomeTabEditData.h
    GenomeTabLayoutData.h
    GenomeTabWidget.cpp
    GenomeTabWidget.h
    GenomeWindowEditData.h
    GuiFacadeImpl.cpp
    GuiFacadeImpl.h
    GuiLogger.cpp
    GuiLogger.h
    HelpStrings.h
    ImageToPatternDialog.cpp
    ImageToPatternDialog.h
    InspectionController.cpp
    InspectionController.h
    InspectionWindow.cpp
    InspectionWindow.h
    LastSessionBrowserData.cpp
    LastSessionBrowserData.h
    LayerColorPalette.cpp
    LayerColorPalette.h
    LiveStatisticsHistory.cpp
    LiveStatisticsHistory.h
    LiveStatisticsService.cpp
    LiveStatisticsService.h
    LocalLibraryController.cpp
    LocalLibraryController.h
    LocationController.cpp
    LocationController.h
    LocationWidget.h
    LocationWindow.cpp
    LocationWindow.h
    LoginController.cpp
    LoginController.h
    LoginDialog.cpp
    LoginDialog.h
    LogWindow.cpp
    LogWindow.h
    MainLoopController.cpp
    MainLoopController.h
    MainLoopEntity.cpp
    MainLoopEntity.h
    MainLoopEntityController.cpp
    MainLoopEntityController.h
    MainWindow.cpp
    MainWindow.h
    MarkdownRenderer.cpp
    MarkdownRenderer.h
    MassEditDialog.cpp
    MassEditDialog.h
    McpController.cpp
    McpController.h
    McpSettingsDialog.cpp
    McpSettingsDialog.h
    McpWindow.cpp
    McpWindow.h
    MenuBarInfoWidget.cpp
    MenuBarInfoWidget.h
    ModalWindow.cpp
    ModalWindow.h
    MultiplierWidget.cpp
    MultiplierWidget.h
    MutationRatesDialog.cpp
    MutationRatesDialog.h
    MutationRatesWidget.cpp
    MutationRatesWidget.h
    NetworkSettingsDialog.cpp
    NetworkSettingsDialog.h
    NetworkTransferController.cpp
    NetworkTransferController.h
    NeuralNetEditorWidget.cpp
    NeuralNetEditorWidget.h
    NewSimulationDialog.cpp
    NewSimulationDialog.h
    NewSimulationService.cpp
    NewSimulationService.h
    NewPasswordDialog.cpp
    NewPasswordDialog.h
    NodeEditorWidget.cpp
    NodeEditorWidget.h
    OverlayController.cpp
    OverlayController.h
    PictureGuiService.cpp
    PictureGuiService.h
    PreviewDescView.cpp
    PreviewDescView.h
    PreviewSettingsDialog.cpp
    PreviewSettingsDialog.h
    PreviewViewport.cpp
    PreviewViewport.h
    PreviewWidget.cpp
    PreviewWidget.h
    RecorderController.cpp
    RecorderController.h
    RecorderWindow.cpp
    RecorderWindow.h
    ResetPasswordDialog.cpp
    ResetPasswordDialog.h
    ResizeWorldDialog.cpp
    ResizeWorldDialog.h
    ResourcePreviewWidget.cpp
    ResourcePreviewWidget.h
    SavePictureDialog.cpp
    SavePictureDialog.h
    SaveSimulationDialog.cpp
    SaveSimulationDialog.h
    ScissorsController.cpp
    ScissorsController.h
    SelectionController.cpp
    SelectionController.h
    SelectionWidget.cpp
    SelectionWidget.h
    SignalsBufferDialog.cpp
    SignalsBufferDialog.h
    SimulationInteractionController.cpp
    SimulationInteractionController.h
    SimulationParametersBaseWidget.cpp
    SimulationParametersBaseWidget.h
    SimulationParametersMainWindow.cpp
    SimulationParametersMainWindow.h
    SimulationParametersSourceWidget.cpp
    SimulationParametersSourceWidget.h
    SimulationParametersLayerWidget.cpp
    SimulationParametersLayerWidget.h
    SimulationScrollbars.cpp
    SimulationScrollbars.h
    SimulationView.cpp
    SimulationView.h
    SpatialControlWindow.cpp
    SpatialControlWindow.h
    SpecificationGuiService.cpp
    SpecificationGuiService.h
    StartupCheckService.cpp
    StartupCheckService.h
    StatisticsWindow.cpp
    StatisticsWindow.h
    StyleService.cpp
    StyleService.h
    TemporalControlWindow.cpp
    TemporalControlWindow.h
    UiController.cpp
    UiController.h
    Viewport.cpp
    Viewport.h
    WindowController.cpp
    WindowController.h)

target_link_libraries(GuiImpl Base)
target_link_libraries(GuiImpl ConsoleUi)
target_link_libraries(GuiImpl Data)
target_link_libraries(GuiImpl EngineInterface)
target_link_libraries(GuiImpl GuiInterface)
target_link_libraries(GuiImpl McpToolsInterface)
target_link_libraries(GuiImpl Network)
target_link_libraries(GuiImpl PersisterInterface)
target_link_libraries(GuiImpl RenderingInterface)
target_link_libraries(GuiImpl Video)

target_include_directories(GuiImpl
    PRIVATE
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

if(NOT ALIEN_BUILD_METAL_GUI)
    target_link_libraries(GuiImpl cudart)
endif()
target_link_libraries(GuiImpl im_file_dialog)
target_link_libraries(GuiImpl Boost::boost)
target_link_libraries(GuiImpl imgui::imgui)
target_link_libraries(GuiImpl implot::implot)
target_link_libraries(GuiImpl glfw)
target_link_libraries(GuiImpl OpenSSL::SSL OpenSSL::Crypto)

# GLFW must not pull in the OpenGL headers
target_compile_definitions(GuiImpl PRIVATE GLFW_INCLUDE_NONE)

target_precompile_headers(GuiImpl PRIVATE
    <algorithm>
    <chrono>
    <cmath>
    <filesystem>
    <functional>
    <map>
    <memory>
    <optional>
    <ranges>
    <sstream>
    <string>
    <unordered_map>
    <unordered_set>
    <variant>
    <vector>
    <imgui.h>
    <boost/algorithm/string.hpp>
)

if (MSVC)
    target_compile_options(GuiImpl PRIVATE "/MP")
endif()

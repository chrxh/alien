; Windows installer of ALIEN, built by build-installer.bat. Opened directly in Inno Setup,
; the script packages the IDE build tree of build-windows-ninja.bat.

#if Ver < EncodeVer(6, 3, 0)
  #error Inno Setup 6.3 or newer is required.
#endif

#define RootDir ExtractFileDir(RemoveBackslashUnlessRoot(SourcePath))

#ifndef BuildDir
  #define BuildDir RootDir + "\build-ninja\Release"
#endif
#define BuildDir RemoveBackslashUnlessRoot(BuildDir)

#if !FileExists(BuildDir + "\alien.exe")
  #error alien.exe was not found in the build directory. Build ALIEN first.
#endif

#define AppVersion ""
#define FileHandle
#sub ReadVersionLine
  #define FileLine = FileRead(FileHandle)
  #if Pos("ProgramVersion = ", FileLine) > 0
    #define public AppVersion = Copy(FileLine, Pos('"', FileLine) + 1, RPos('"', FileLine) - Pos('"', FileLine) - 1)
  #endif
#endsub
#for {FileHandle = FileOpen(RootDir + "\source\Base\Resources.cpp"); FileHandle && !FileEof(FileHandle); ""} ReadVersionLine
#if FileHandle
  #expr FileClose(FileHandle)
#endif
#if AppVersion == ""
  #error The program version was not found in source\Base\Resources.cpp.
#endif
#define DashPos Pos("-", AppVersion)
#define NumericVersion DashPos > 0 ? Copy(AppVersion, 1, DashPos - 1) : AppVersion

[Setup]
AppId={{4B02A122-BEF0-4D7B-9D03-936F8A3902C4}
AppName=ALIEN
AppVersion={#AppVersion}
AppPublisher=Christian Heinemann
AppPublisherURL=https://alien-project.org
AppSupportURL=https://github.com/chrxh/alien/issues
VersionInfoVersion={#NumericVersion}
; ALIEN writes its log and autosaves into its own folder, so it is installed per user
; into a folder the user can write to.
PrivilegesRequired=lowest
DefaultDirName={autopf}\ALIEN
DefaultGroupName=ALIEN
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
SetupIconFile=alien-setup.ico
UninstallDisplayIcon={app}\alien.exe
UninstallDisplayName=ALIEN
OutputDir=build
OutputBaseFilename=alien-setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: startmenuicon; Description: "Create a &Start menu entry"; GroupDescription: "Shortcuts:"
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "Shortcuts:"; Flags: unchecked

; Files of the former AMD version
[InstallDelete]
Type: files; Name: "{app}\alien-amd.exe"
Type: files; Name: "{app}\alien-cli-amd.exe"
Type: files; Name: "{app}\amdhip64*.dll"

; ALIEN cannot create savepoints before this folder exists.
[Dirs]
Name: "{app}\resources\autosave"

[Files]
Source: "{#BuildDir}\alien.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#BuildDir}\alien-cli.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#BuildDir}\*.dll"; Excludes: "gtest*.dll,gmock*.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#RootDir}\resources\*"; Excludes: "\autosave"; DestDir: "{app}\resources"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#RootDir}\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion

; ALIEN looks for its resources in the working directory.
[Icons]
Name: "{group}\ALIEN"; Filename: "{app}\alien.exe"; WorkingDir: "{app}"; Tasks: startmenuicon
Name: "{group}\{cm:UninstallProgram,ALIEN}"; Filename: "{uninstallexe}"; Tasks: startmenuicon
Name: "{autodesktop}\ALIEN"; Filename: "{app}\alien.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\alien.exe"; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,ALIEN}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: files; Name: "{app}\log.txt"
Type: files; Name: "{app}\profile.txt"
Type: files; Name: "{app}\trace.txt"

[Code]
function ContainsNonAsciiCharacters(const Text: String): Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 1 to Length(Text) do
    if Ord(Text[I]) > 127 then
      Result := True;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = wpSelectDir) and not WizardSilent and ContainsNonAsciiCharacters(WizardDirValue) then
    Result := MsgBox('The folder contains non-English characters, which can prevent ALIEN from starting. Install it there anyway?'
      + #13#10#13#10 + 'Choose No to select another folder, for example C:\ALIEN.', mbConfirmation, MB_YESNO) = IDYES;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  AutosaveDir: String;
  SimulationsDir: String;
begin
  AutosaveDir := ExpandConstant('{app}\resources\autosave');
  SimulationsDir := ExpandConstant('{app}\simulations');
  // RemoveDir fails if the folder is not empty.
  if (CurUninstallStep = usUninstall) and not UninstallSilent and DirExists(AutosaveDir) and not RemoveDir(AutosaveDir) then
    if MsgBox('Also delete the autosaves and saved simulations in ' + AutosaveDir + '?', mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      DelTree(AutosaveDir, True, True, True);
  if (CurUninstallStep = usUninstall) and not UninstallSilent and DirExists(SimulationsDir) and not RemoveDir(SimulationsDir) then
    if MsgBox('Also delete the saved simulations in ' + SimulationsDir + '?', mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      DelTree(SimulationsDir, True, True, True);
end;

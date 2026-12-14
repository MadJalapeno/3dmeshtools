; Windows installer for 3D Mesh Tools: one setup.exe that installs the whole suite -
; 3D Mesh Tools, 3D Mesh Compare, 3D Mesh Sections and the command-line program - into
; one folder, with a Start-menu shortcut for each window program and an uninstaller.
;
; Built by:  python packaging/build.py --installer
; (which passes AppVersion and SourceDir; needs Inno Setup 6: ISCC.exe)

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\3D Mesh Tools"
#endif

#define AppName "3D Mesh Tools"
#define AppURL "https://3dmeshtools.com"

[Setup]
; AppId identifies the app to Windows across versions (upgrades, uninstall): never change it.
AppId={{3C4E585D-B93F-4EEE-B960-D9C132B7636C}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppName}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}
VersionInfoVersion={#AppVersion}
; Install for the current user (no admin needed) by default; the user can choose
; "all users" instead. {autopf} follows that choice.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
AllowNoIcons=yes
LicenseFile=..\LICENSE
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName={#AppName} {#AppVersion}
UninstallDisplayIcon={app}\3D Mesh Tools.exe
WizardStyle=modern
SetupIconFile=icon.ico
; Strong compression: one solid LZMA2 stream over everything
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
OutputDir=..\dist\installer
OutputBaseFilename=3DMeshTools-{#AppVersion}-setup

[Tasks]
Name: "desktopicon"; Description: "Create desktop shortcuts"; GroupDescription: "Shortcuts:"; Flags: unchecked

[InstallDelete]
; An upgrade replaces the libraries completely: files left over from an older version
; could be picked up instead of the new ones.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\3D Mesh Tools"; Filename: "{app}\3D Mesh Tools.exe"; WorkingDir: "{userdocs}"
Name: "{group}\3D Mesh Compare"; Filename: "{app}\3D Mesh Compare.exe"; WorkingDir: "{userdocs}"
Name: "{group}\3D Mesh Sections"; Filename: "{app}\3D Mesh Sections.exe"; WorkingDir: "{userdocs}"
Name: "{autodesktop}\3D Mesh Tools"; Filename: "{app}\3D Mesh Tools.exe"; WorkingDir: "{userdocs}"; Tasks: desktopicon
Name: "{autodesktop}\3D Mesh Compare"; Filename: "{app}\3D Mesh Compare.exe"; WorkingDir: "{userdocs}"; Tasks: desktopicon
Name: "{autodesktop}\3D Mesh Sections"; Filename: "{app}\3D Mesh Sections.exe"; WorkingDir: "{userdocs}"; Tasks: desktopicon

[Run]
Filename: "{app}\3D Mesh Tools.exe"; Description: "Start 3D Mesh Tools"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; anything written next to the programs after install (e.g. Python bytecode caches)
Type: filesandordirs; Name: "{app}\_internal"

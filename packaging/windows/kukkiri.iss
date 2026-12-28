#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef Spanning
  #define Spanning "no"
#endif
#ifndef Variant
  #define Variant ""
#endif
#if Variant == ""
  #define Stack "Python, PyTorch and TensorRT"
  #define StackSize "3 GB"
#else
  #define Stack "Python and PyTorch"
  #define StackSize "3 GB"
#endif
#ifndef Compression
  #define Compression "lzma2/max"
#endif

[Setup]
#if Variant == ""
AppId={{6F1C8E2A-3B7D-4C1E-9A55-0D4E2B7C9F10}
#else
AppId={{6F1C8E2A-3B7D-4C1E-9A55-0D4E2B7C9F11}
#endif
AppName=kukkiri{#Variant == "" ? "" : " (AMD)"}
AppVersion={#AppVersion}
AppPublisher=kukkiri authors
AppPublisherURL=https://kukkiri.com
DefaultDirName={localappdata}\Programs\kukkiri{#Variant == "" ? "" : "-" + Variant}
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
LicenseFile=..\..\LICENSE
OutputDir=..\..\dist
OutputBaseFilename=kukkiri-setup-{#Variant == "" ? "" : Variant + "-"}{#AppVersion}
Compression={#Compression}
SolidCompression=yes
LZMANumBlockThreads=4
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DiskSpanning={#Spanning}
DiskSliceSize=2000000000
SetupIconFile=kukkiri.ico
UninstallDisplayIcon={app}\kukkiri.ico
WizardStyle=modern
ArchiveExtraction=enhanced/nopassword
ExtraDiskSpaceRequired=33285996544

[Messages]
SelectDirBrowseLabel=kukkiri and the models it downloads on first use (up to about 17 GB for kiyo-ltx) will be stored in this folder. To continue, click Next. If you would like to select a different folder, click Browse.

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
Source: "..\..\dist\app\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
Source: "..\..\dist\runtime.7z"; Flags: dontcopy nocompression
Source: "kukkiri.ico"; DestDir: "{app}"

[Icons]
Name: "{autoprograms}\kukkiri{#Variant == "" ? "" : " (AMD)"}"; Filename: "{app}\pythonw.exe"; Parameters: """{app}\kukkiri-gui.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\kukkiri.ico"
Name: "{autodesktop}\kukkiri{#Variant == "" ? "" : " (AMD)"}"; Filename: "{app}\pythonw.exe"; Parameters: """{app}\kukkiri-gui.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\kukkiri.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\pythonw.exe"; Parameters: """{app}\kukkiri-gui.pyw"""; Description: "Start kukkiri"; Flags: postinstall nowait skipifsilent; Check: RuntimeUnpacked

[InstallDelete]
Type: filesandordirs; Name: "{app}\Lib\site-packages"
Type: filesandordirs; Name: "{app}\weights"
Type: files; Name: "{app}\test-build.txt"

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
Type: filesandordirs; Name: "{localappdata}\kukkiri\logs"

[Code]
var
  UnpackError: String;

function RuntimeUnpacked: Boolean;
begin
  Result := UnpackError = '';
end;

// runtime.7z is first copied to {tmp} (usually on C:), which the free-space check on the install folder does not cover
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Free, Total: Int64;
begin
  Result := '';
  if GetSpaceOnDisk64(ExpandConstant('{tmp}'), Free, Total) and (Free < 4294967296) then
    Result := 'kukkiri needs about 4 GB free on the drive of your temporary folder (' + ExpandConstant('{tmp}') +
      ') while it installs. Free some space there and run the installer again.';
end;

function OnUnpackProgress(const ArchiveName, FileName: String; const Progress, ProgressMax: Int64): Boolean;
begin
  WizardForm.FilenameLabel.Caption := FileName;
  if ProgressMax > 0 then
    WizardForm.ProgressGauge.Position := Round(1000.0 * Progress / ProgressMax);
  Result := True;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then begin
    WizardForm.ProgressGauge.Min := 0;
    WizardForm.ProgressGauge.Max := 1000;
    WizardForm.ProgressGauge.Position := 0;
    WizardForm.StatusLabel.Caption := 'Copying {#Stack} ({#StackSize})...';
    WizardForm.FilenameLabel.Caption := '';
    try
      ExtractTemporaryFile('runtime.7z');
      WizardForm.StatusLabel.Caption := 'Unpacking {#Stack} (a few minutes)...';
      ExtractArchive(ExpandConstant('{tmp}\runtime.7z'), ExpandConstant('{app}'), '', True, @OnUnpackProgress);
    except
      UnpackError := GetExceptionMessage;
    end;
    DeleteFile(ExpandConstant('{tmp}\runtime.7z'));
    if UnpackError <> '' then begin
      Log('runtime unpack failed: ' + UnpackError);
      SuppressibleMsgBox('kukkiri could not finish installing: unpacking {#Stack} failed.' + #13#10#13#10 +
        UnpackError + #13#10#13#10 + 'Check that the drive has enough free space and that kukkiri is closed, then run the ' +
        'installer again.', mbCriticalError, MB_OK, IDOK);
    end;
  end;
end;

function GetCustomSetupExitCode: Integer;
begin
  if UnpackError <> '' then Result := 1 else Result := 0;
end;

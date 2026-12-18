@echo off
rem Builds neutron_g4 and neutron_ct_g4 (Geant4 11.1 + NCrystalGeant4, Visual Studio 2019 x64, Release) into
rem .\build\Release. Needs G4_INSTALL (the Geant4 install prefix) and NCRYSTAL_PYTHON (the Python environment with
rem ncrystal and ncrystal-geant4), and optionally VS_SETUP (a script that sets up the compiler), set in the environment
rem or in a local_env.bat next to this file.
if exist "%~dp0local_env.bat" call "%~dp0local_env.bat"
if "%G4_INSTALL%"=="" ( echo set G4_INSTALL to the Geant4 install prefix & exit /b 1 )
if "%NCRYSTAL_PYTHON%"=="" ( echo set NCRYSTAL_PYTHON to the Python environment with ncrystal-geant4 & exit /b 1 )
if not "%VS_SETUP%"=="" ( call "%VS_SETUP%" || exit /b 1 )
set "PATH=%NCRYSTAL_PYTHON%\Scripts;%PATH%"
set "SITE=%NCRYSTAL_PYTHON%\Lib\site-packages"
if not exist "%~dp0build" mkdir "%~dp0build"
pushd "%~dp0build"
if not exist CMakeCache.txt (
  cmake -G "Visual Studio 16 2019" -A x64 -DCMAKE_BUILD_TYPE=Release ^
    -DGeant4_DIR="%G4_INSTALL%\lib\cmake\Geant4" ^
    -DNCrystalGeant4_DIR="%SITE%\ncrystal_geant4\cmake" ^
    -DNCrystal_DIR="%SITE%\_ncrystal_core\data\lib\cmake\NCrystal" "%~dp0."
  if errorlevel 1 ( popd & exit /b 1 )
)
cmake --build . --config Release
set RC=%errorlevel%
popd
exit /b %RC%

@echo off
rem Builds neutron_g4 (Geant4 11.1.1 + NCrystalGeant4, VS2019 x64, Release) into .\build\Release\neutron_g4.exe
call D:\g4gpu\setupenv.bat || exit /b 1
set "PATH=C:\Program Files\CMake\bin;C:\Users\jorda\miniconda3\Scripts;%PATH%"
if not exist "%~dp0build" mkdir "%~dp0build"
pushd "%~dp0build"
if not exist CMakeCache.txt (
  cmake -G "Visual Studio 16 2019" -A x64 -DCMAKE_BUILD_TYPE=Release ^
    -DGeant4_DIR=D:/Documents/Geant4/Windows/geant4-v11.1.1-install/lib/cmake/Geant4 ^
    -DNCrystalGeant4_DIR=C:/Users/jorda/miniconda3/Lib/site-packages/ncrystal_geant4/cmake ^
    -DNCrystal_DIR=C:/Users/jorda/miniconda3/Lib/site-packages/_ncrystal_core/data/lib/cmake/NCrystal "%~dp0."
  if errorlevel 1 ( popd & exit /b 1 )
)
cmake --build . --config Release
set RC=%errorlevel%
popd
exit /b %RC%

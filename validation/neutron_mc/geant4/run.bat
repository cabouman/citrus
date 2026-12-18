@echo off
rem Runs neutron_g4 (or %APP%, e.g. set APP=neutron_ct_g4) with the Geant4 11.1.1 data sets and NCrystal; paths as
rem in build.bat (G4_INSTALL, NCRYSTAL_PYTHON, from the environment or local_env.bat).
rem   run.bat <scene_dir> <histories> <seed> <out_prefix> [first_view num_views]
setlocal
if exist "%~dp0local_env.bat" call "%~dp0local_env.bat"
if "%G4_INSTALL%"=="" ( echo set G4_INSTALL to the Geant4 install prefix & exit /b 1 )
set "PATH=%G4_INSTALL%\bin;%NCRYSTAL_PYTHON%\Scripts;%PATH%"
set G4DATA=%G4_INSTALL%\share\Geant4\data
set G4LEDATA=%G4DATA%\G4EMLOW8.2
set G4LEVELGAMMADATA=%G4DATA%\PhotonEvaporation5.7
set G4RADIOACTIVEDATA=%G4DATA%\RadioactiveDecay5.6
set G4PARTICLEXSDATA=%G4DATA%\G4PARTICLEXS4.0
set G4PIIDATA=%G4DATA%\G4PII1.3
set G4REALSURFACEDATA=%G4DATA%\RealSurface2.2
set G4SAIDXSDATA=%G4DATA%\G4SAIDDATA2.0
set G4ABLADATA=%G4DATA%\G4ABLA3.1
set G4INCLDATA=%G4DATA%\G4INCL1.0
set G4ENSDFSTATEDATA=%G4DATA%\G4ENSDFSTATE2.3
set G4NEUTRONHPDATA=%G4DATA%\G4NDL4.7
set NCRYSTAL_DATA_PATH=%~f1
if "%APP%"=="" set APP=neutron_g4
"%~dp0build\Release\%APP%.exe" "%~f1\scene.txt" %2 %3 %4 %5 %6
exit /b %errorlevel%

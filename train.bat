@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m mlagents.trainers.learn "config_v3.yaml" --run-id=Etap2_Cargo_v3
pause
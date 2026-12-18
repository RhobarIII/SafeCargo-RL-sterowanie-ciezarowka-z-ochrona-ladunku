@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m mlagents.trainers.learn "config.yaml" --run-id=Etap2_Cargo_v2 --resume
pause
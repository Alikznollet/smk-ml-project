# smk-ml-project

### How to run

In order to run the project, you will need to set a few things up first. 

**1. System Dependencies**  
The first thing you will need to do is download and build [stable-retro](https://www.stableretro.com/). Building `stable-retro` (a fork of gym-retro) requires certain C++ static libraries on Linux. If you are on Fedora, for example, you will need to install this before syncing your Python packages:
```bash
sudo dnf install libstdc++-static
```
(More information on stable-retro can be found [here](https://www.stableretro.com/))  

**2. Install Python Dependencies**  
This project uses uv for package management. Initialize the virtual environment and install all required libraries by running this in the root directory:
```bash
uv sync
```

**3. Obtain and Import the ROM**  
You will need to obtain a valid Super Mario Kart SNES ROM from a legal source. stable-retro does not come with the game files.
After obtaining the rom, you will need to put it in the ***data/SuperMarioKart-Snes*** directory and name it ***rom.sfc***
> ***Note:*** please obtain a USA version of the rom as europe and japan have different internal mappings and/or display frequencies and should therefore not work in this project.

**4. Run the Project**  
Make sure to always run your scripts through the uv virtual environment so it can locate the installed packages:
```bash
uv run python src/smk_ml_project/test_live.py
```

//TODO add here as project gets better and more defined archi
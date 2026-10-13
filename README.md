# smk-ml-project

### How to run

In order to run the project, you will need to set a few things up first. 

**1. System Dependencies**  
Building `stable-retro` (a fork of gym-retro) requires certain C++ static libraries on Linux. If you are on Fedora, for example, you will need to install this before syncing your Python packages:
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
uv run start
```

### Training Rules

1. Whenever a Wrapper is used by a model you care about, you are to no longer change the code or class name of that wrapper. If you want to modify and iterate on it, make another class!

### Important RAM States.

#### "surface"

64 = Road,
84 = Offroad
128 = Wall

// TODO: Look for a lot more handy ram states

RAM VALUES: https://datacrystal.tcrf.net/wiki/Super_Mario_Kart/RAM_map

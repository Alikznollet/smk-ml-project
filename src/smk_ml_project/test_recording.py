import stable_retro
import os
import imageio

def main():
    stable_retro.data.Integrations.add_custom_path(os.path.abspath("./data"))
    
    # Headless rendering - never attempts to open a window
    env = stable_retro.make(
        game="SuperMarioKart-Snes", 
        inttype=stable_retro.data.Integrations.CUSTOM,
        render_mode="rgb_array"
    )
    
    obs, info = env.reset()
    print("Game loaded! Recording 300 frames (5 seconds)...")
    
    frames = []
    
    for frame in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Capture the raw pixels
        pixel_data = env.render()
        frames.append(pixel_data)
        
        if terminated or truncated:
            obs, info = env.reset()
            
    env.close()
    
    # Save the captured pixels as an MP4 file
    print("Saving to mario_ai_test.mp4...")
    imageio.mimsave('mario_ai_test.mp4', frames, fps=60)
    print("Done! Open mario_ai_test.mp4 in your Windows folder.")

if __name__ == "__main__":
    main()

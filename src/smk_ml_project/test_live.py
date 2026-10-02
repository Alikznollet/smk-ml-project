import stable_retro
import os
import cv2

def main():
    stable_retro.data.Integrations.add_custom_path(os.path.abspath("./data"))

    print("Initializing Super Mario Kart (Headless)...")
    # Launch without a display window
    env = stable_retro.make(
        game="SuperMarioKart-Snes",
        inttype=stable_retro.data.Integrations.CUSTOM,
        render_mode="rgb_array"
    )
    
    obs, info = env.reset()
    print("Game loaded successfully!")
    
    # Simulate 60 random button presses (1 second of game time)
    while True:
        action = env.action_space.sample() # Press random buttons
        obs, reward, terminated, truncated, info = env.step(action)

        frame_bgr = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)
        frame_enlarged = cv2.resize(frame_bgr, (512, 448), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("Super Mario Kart ML Training", frame_enlarged)

        if cv2.waitKey(16) & 0xFF == ord('q'):
            break

        if terminated or truncated:
            obs, info = env.reset()
        
    env.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

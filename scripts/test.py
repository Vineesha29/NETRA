import airsim, time

client = airsim.MultirotorClient()
client.confirmConnection()
print("Connected")

client.enableApiControl(True)
print("API control enabled")

client.armDisarm(True)
print("Armed")

client.takeoffAsync().join()
print("Takeoff done")

client.moveToZAsync(-30, 5).join()
print("Altitude reached")

time.sleep(5)
client.landAsync().join()
print("Landed")
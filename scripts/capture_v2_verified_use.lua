
-- capture.lua
-- Capture only. Radar and DCA1000 must already be configured in Studio
-- (StaticConfig, DataConfig, SensorConfig all Set, DCA1000 connected).
-- One recording per run. Same Studio calls as the hardware-verified version.
--
-- No frame count / periodicity needed here: the radar stops by itself after Studio's
-- "No of Frames". The script watches the recording file and stops the recorder once the
-- file has stopped growing for 3 s (= all frames are in).

local output_dir = "C:\\Users\\guest0\\Documents\\Github\\Radar\\bins"

-- Change this line before each run (new name each run, so nothing is overwritten):
local file_name = "car_001.bin"

local settle_ms = 3000         -- file unchanged this long after data started -> done
local max_wait_ms = 300000     -- safety stop after 5 min (longest planned run is 60 s)
local poll_ms = 1000

local output_path = output_dir .. "\\" .. file_name
-- Studio writes <name>_Raw_0.bin (it appends _Raw_0), so watch that file.
local raw_path = output_dir .. "\\" .. file_name:gsub("%.bin$", "") .. "_Raw_0.bin"

local function file_size(path)
    local f = io.open(path, "rb")
    if not f then
        return -1
    end
    local size = f:seek("end")
    f:close()
    return size or -1
end

WriteToLog("\n[STAP] Arming capture: " .. output_path .. "\n", "green")
ar1.CaptureCardConfig_StartRecord(output_path, 1)
RSTD.Sleep(2000)

WriteToLog("[STAP] Starting frames...\n", "green")
ar1.StartFrame()

local waited, still_ms, last = 0, 0, -1
while waited < max_wait_ms do
    RSTD.Sleep(poll_ms)
    waited = waited + poll_ms
    local size = file_size(raw_path)
    if size > 0 and size == last then
        still_ms = still_ms + poll_ms
        if still_ms >= settle_ms then
            break
        end
    else
        still_ms = 0
    end
    last = size
end

if waited >= max_wait_ms then
    WriteToLog("[STAP] Safety stop after " .. max_wait_ms / 1000 .. " s (file never settled or not found: " ..
               raw_path .. ")\n", "red")
end

WriteToLog("[STAP] Stopping recording...\n", "green")
ar1.CaptureCardConfig_StopRecord()
RSTD.Sleep(1500)

local size = file_size(raw_path)
if size > 0 then
    WriteToLog(string.format("[STAP] Done: %s  %d bytes = %.0f KB (car regular full = 16384 KB, " ..
               "highway full = 180000 KB, overlook full = 288000 KB)\n", raw_path, size, size / 1024), "green")
else
    WriteToLog("[STAP] Done, but could not read " .. raw_path .. ": check the bins folder.\n", "red")
end

local AC_URL = "https://raw.githubusercontent.com/milkagamestudio-png/Waze-decomp/refs/heads/main/ac%20bypass(1).txt"
local SLEEPY_URL = "https://raw.githubusercontent.com/milkagamestudio-png/-Gcfvfvfvfvfvdvfvddvdvdvdcdcd/refs/heads/main/SLEEPYRUNNABLE.txt"

local ac_ok = pcall(function()
    loadstring(game:HttpGet(AC_URL))()
end)

local armed = false
for _ = 1, 80 do
    task.wait(0.2)
    if _G.NYX_AC and _G.NYX_AC.state and _G.NYX_AC.state.phase == "armed" then
        armed = true
        break
    end
end

if ac_ok and armed then
    print("[Milka Bypass] Anti-Cheat Disable succeful")
else
    print("[Milka Bypass] Anti-Cheat Disable NOT succeful")
end

local MILKA_COLOR = Color3.fromRGB(138, 43, 226)

local src = game:HttpGet(SLEEPY_URL)
src = src:gsub("Sleepy", "Milka")
src = src:gsub("SLEEPY", "MILKA")

local inject = [[
do
    task.spawn(function()
        repeat task.wait(0.1) until getgenv().library and getgenv().library.items
        local lib = getgenv().library
        pcall(function()
            if lib.items then
                for _, v in pairs(lib.items:GetDescendants()) do
                    if v:IsA("Frame") or v:IsA("TextButton") or v:IsA("TextLabel") then
                        if v.BackgroundColor3 then
                            v.BackgroundColor3 = Color3.fromRGB(138, 43, 226)
                        end
                    end
                end
            end
        end)
    end)
end
]]

local ok, err = pcall(function()
    loadstring(src .. "\n" .. inject)()
end)

if not ok then
    warn("[Milka Bypass] Milka UI load error: " .. tostring(err))
end
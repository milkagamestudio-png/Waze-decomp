-- Milka: Turbo Soccer
-- Based on Nightline Research: Turbo Soccer / Nightline UI (Night Studios, etherealhub.cc), CC BY-NC-SA 4.0.
-- Nexto (Rolv-Arild, CC BY-NC-SA 4.0), Ripple (Rolv-Arild; Luau port from Catware). Non-commercial use.

local MILKA_LIB_URL = "https://raw.githubusercontent.com/milkagamestudio-png/Turbo-soccer/refs/heads/main/Milka_Library.lua"

local MODULES = {}
MODULES['nexto'] = function(...)

local Nexto = {}

local LAYOUT = {
	{"qp0w", 4096}, {"qp0b", 128}, {"qp2w", 16384}, {"qp2b", 128},
	{"kv0w", 3072}, {"kv0b", 128}, {"kv2w", 16384}, {"kv2b", 128},
}
for blk = 0, 1 do
	for _, n in {
		{"norm1.weight", 128}, {"norm1.bias", 128}, {"norm2.weight", 128}, {"norm2.bias", 128},
		{"attention.in_proj_weight", 49152}, {"attention.in_proj_bias", 384},
		{"attention.out_proj.weight", 16384}, {"attention.out_proj.bias", 128},
		{"norm3.weight", 128}, {"norm3.bias", 128},
		{"linear1.weight", 65536}, {"linear1.bias", 512}, {"linear2.weight", 65536}, {"linear2.bias", 128},
	} do table.insert(LAYOUT, {"b" .. blk .. "." .. n[1], n[2]}) end
end
table.insert(LAYOUT, {"headw", 11520})
table.insert(LAYOUT, {"headb", 90})
table.insert(LAYOUT, {"lut", 720})

local function b64decode(s)
	local map = {}
	local chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
	for i = 1, 64 do map[string.byte(chars, i)] = i - 1 end
	s = s:gsub("[^%w%+/=]", "")
	local n = #s
	local out = buffer.create(n // 4 * 3)
	local o = 0
	for i = 1, n, 4 do
		local a, b, c, d = string.byte(s, i, i + 3)
		local x = map[a] * 262144 + map[b] * 4096 + (map[c] or 0) * 64 + (map[d] or 0)
		buffer.writeu8(out, o, x // 65536) o += 1
		if c ~= 61 then buffer.writeu8(out, o, (x // 256) % 256) o += 1 end
		if d ~= 61 then buffer.writeu8(out, o, x % 256) o += 1 end
	end
	return out, o
end

function Nexto.load(b64)
	local dec = (crypt and crypt.base64decode) or base64_decode
	local buf
	if dec then
		local ok, bytes = pcall(dec, b64)
		if ok and type(bytes) == "string" then buf = buffer.fromstring(bytes) end
	end
	if not buf then buf = b64decode(b64) end
	local W, off = {}, 0
	for _, e in LAYOUT do
		local t = table.create(e[2])
		for i = 1, e[2] do t[i] = buffer.readf32(buf, off) off += 4 end
		W[e[1]] = t
	end
	assert(off == buffer.len(buf), "weights file has the wrong size")
	Nexto.W = W

	local lut = {}
	for a = 1, 90 do
		local r = {}
		for k = 1, 8 do r[k] = W.lut[(a - 1) * 8 + k] end
		lut[a] = r
	end
	Nexto.Actions = lut
	return Nexto
end

local function linear(W, b, x, nin, nout, out, relu)
	for o = 1, nout do
		local s = b[o]
		local base = (o - 1) * nin
		for i = 1, nin, 4 do
			local k = base + i
			s += W[k] * x[i] + W[k + 1] * x[i + 1] + W[k + 2] * x[i + 2] + W[k + 3] * x[i + 3]
		end
		if relu and s < 0 then s = 0 end
		out[o] = s
	end
	return out
end

local function linearAt(W, b, row0, x, nin, nout, out)
	for o = 1, nout do
		local r = row0 + o - 1
		local s = b[r + 1]
		local base = r * nin
		for i = 1, nin, 4 do
			local k = base + i
			s += W[k] * x[i] + W[k + 1] * x[i + 1] + W[k + 2] * x[i + 2] + W[k + 3] * x[i + 3]
		end
		out[o] = s
	end
	return out
end

local nz = table.create(24, 0)
local function linearSparse(W, b, x, nin, nout, out, relu)
	local cnt = 0
	for i = 1, nin do if x[i] ~= 0 then cnt += 1 nz[cnt] = i end end
	for o = 1, nout do
		local s = b[o]
		local base = (o - 1) * nin
		for k = 1, cnt do local i = nz[k] s += W[base + i] * x[i] end
		if relu and s < 0 then s = 0 end
		out[o] = s
	end
	return out
end
local function layerNorm(x, w, b, n, out)
	local mu = 0
	for i = 1, n do mu += x[i] end
	mu /= n
	local var = 0
	for i = 1, n do local d = x[i] - mu var += d * d end
	local inv = 1 / math.sqrt(var / n + 1e-5)
	for i = 1, n do out[i] = (x[i] - mu) * inv * w[i] + b[i] end
	return out
end

local u, ebar, sc = table.create(128, 0), table.create(128, 0), {}
local SCALE = 1 / math.sqrt(32)
local function attend(Q, inW, inB, Es, N, out, attn)
	for h = 0, 3 do
		local h0 = h * 32
		for i = 1, 128 do u[i] = 0 end
		for d = 1, 32 do
			local qd = Q[h0 + d] * SCALE
			local base = (128 + h0 + d - 1) * 128
			for i = 1, 128, 4 do
				local k = base + i
				u[i] += qd * inW[k] u[i + 1] += qd * inW[k + 1] u[i + 2] += qd * inW[k + 2] u[i + 3] += qd * inW[k + 3]
			end
		end
		local mx = -math.huge
		for j = 1, N do
			local e, s = Es[j], 0
			for i = 1, 128, 4 do s += u[i] * e[i] + u[i + 1] * e[i + 1] + u[i + 2] * e[i + 2] + u[i + 3] * e[i + 3] end
			sc[j] = s
			if s > mx then mx = s end
		end
		local sum = 0
		for j = 1, N do local x = math.exp(sc[j] - mx) sc[j] = x sum += x end
		for i = 1, 128 do ebar[i] = 0 end
		for j = 1, N do
			local w, e = sc[j] / sum, Es[j]
			if attn then attn[j] += w / 4 end
			for i = 1, 128, 4 do
				ebar[i] += w * e[i] ebar[i + 1] += w * e[i + 1] ebar[i + 2] += w * e[i + 2] ebar[i + 3] += w * e[i + 3]
			end
		end
		for d = 1, 32 do
			local r = 256 + h0 + d - 1
			local base, s = r * 128, inB[r + 1]
			for i = 1, 128, 4 do
				local k = base + i
				s += inW[k] * ebar[i] + inW[k + 1] * ebar[i + 1] + inW[k + 2] * ebar[i + 2] + inW[k + 3] * ebar[i + 3]
			end
			out[h0 + d] = s
		end
	end
end

local t1, t2 = table.create(512, 0), table.create(128, 0)
local E, EN = {}, {}
local function rows(list, n) for j = #list + 1, n do list[j] = table.create(128, 0) end return list end

function Nexto.forward(q, kv, pause)
	local W = Nexto.W
	local N = #kv
	local x = linear(W.qp2w, W.qp2b, linear(W.qp0w, W.qp0b, q, 32, 128, table.create(128, 0), true), 128, 128, table.create(128, 0), true)
	rows(E, N) rows(EN, N)
	for j = 1, N do
		linear(W.kv2w, W.kv2b, linearSparse(W.kv0w, W.kv0b, kv[j], 24, 128, t2, true), 128, 128, E[j], true)
		if pause and j % 4 == 0 then pause() end
	end
	local attn = table.create(N, 0)
	local qn, Q, out = table.create(128, 0), table.create(128, 0), table.create(128, 0)
	for blk = 0, 1 do
		local p = "b" .. blk .. "."
		local inW, inB = W[p .. "attention.in_proj_weight"], W[p .. "attention.in_proj_bias"]
		layerNorm(x, W[p .. "norm1.weight"], W[p .. "norm1.bias"], 128, qn)
		linearAt(inW, inB, 0, qn, 128, 128, Q)
		local n2w, n2b = W[p .. "norm2.weight"], W[p .. "norm2.bias"]
		for j = 1, N do layerNorm(E[j], n2w, n2b, 128, EN[j]) end
		attend(Q, inW, inB, EN, N, out, blk == 1 and attn or nil)
		linear(W[p .. "attention.out_proj.weight"], W[p .. "attention.out_proj.bias"], out, 128, 128, t2, false)
		for i = 1, 128 do x[i] += t2[i] end
		layerNorm(x, W[p .. "norm3.weight"], W[p .. "norm3.bias"], 128, qn)
		if pause then pause() end
		linear(W[p .. "linear1.weight"], W[p .. "linear1.bias"], qn, 128, 512, t1, true)
		linear(W[p .. "linear2.weight"], W[p .. "linear2.bias"], t1, 512, 128, t2, false)
		for i = 1, 128 do x[i] += t2[i] end
	end
	for i = 1, 128 do if x[i] < 0 then x[i] = 0 end end
	local logits = linear(W.headw, W.headb, x, 128, 90, table.create(90, 0), false)
	return logits, attn
end

function Nexto.pick(logits, beta)
	beta = beta or 1
	if beta >= 1 then
		local best, bi = -math.huge, 1
		for i = 1, #logits do if logits[i] > best then best, bi = logits[i], i end end
		return bi
	end
	local k = beta <= 0 and 0 or math.log((beta + 1) / (1 - beta)) / math.log(3)
	local mx = -math.huge
	for i = 1, #logits do if logits[i] * k > mx then mx = logits[i] * k end end
	local sum, ps = 0, {}
	for i = 1, #logits do ps[i] = math.exp(logits[i] * k - mx) sum += ps[i] end
	local r = math.random() * sum
	for i = 1, #logits do r -= ps[i] if r <= 0 then return i end end
	return #logits
end
Nexto.linear, Nexto.linearAt, Nexto.layerNorm, Nexto.linearSparse, Nexto.attend = linear, linearAt, layerNorm, linearSparse, attend

local POS, VEL, FW, UP, ANG = 6, 9, 12, 15, 18
local VECS = {POS, VEL, FW, UP, ANG}
local function put(r, i, v) r[i], r[i + 1], r[i + 2] = v.X, v.Y, v.Z end
local function hasFlip(car)
	if car.isOnGround then return 1 end
	if car.hasDoubleJumped or car.hasFlipped then return 0 end
	return (car.airTimeSinceJump or 0) < 1.25 and 1 or 0
end
Nexto.put, Nexto.hasFlip, Nexto.VECS = put, hasFlip, VECS

local function finish(r, invert)
	if invert then for _, i in VECS do r[i], r[i + 1] = -r[i], -r[i + 1] end end
	for i = 6, 11 do r[i] /= 2300 end
	for i = 18, 20 do r[i] /= 5.5 end
	return r
end

function Nexto.observe(w, prev, invert)
	local car, body = w.car, w.car.body
	local me = table.create(24, 0)
	me[1], me[2] = 1, 1
	put(me, POS, body.pos) put(me, VEL, body.vel) put(me, FW, body.fwd) put(me, UP, body.up) put(me, ANG, body.angVel)
	me[21] = (car.boost or 0) / 100
	me[22] = car.isDemoed and 1 or 0
	me[23] = car.isOnGround and 1 or 0
	me[24] = hasFlip(car)
	finish(me, invert)
	local kv, names = {me}, {"you"}
	local ball = table.create(24, 0)
	ball[4] = 1
	put(ball, POS, w.ball.body.pos) put(ball, VEL, w.ball.body.vel) put(ball, ANG, w.ball.body.angVel)
	table.insert(kv, finish(ball, invert)) table.insert(names, "ball")
	for i, p in w.pads.pads do
		local r = table.create(24, 0)
		r[5] = 1
		put(r, POS, p.pos)
		r[21] = p.isBig and 1 or 0.12
		r[22] = p.isActive and 1 or 0
		table.insert(kv, finish(r, invert)) table.insert(names, (p.isBig and "big boost " or "small boost ") .. i)
	end

	for _, grp in {{w.teammates, 2, "teammate"}, {w.opponents, 3, "opponent"}} do
		for _, oc in grp[1] or {} do
			local ob, r = oc.body, table.create(24, 0)
			r[grp[2]] = 1
			put(r, POS, ob.pos) put(r, VEL, ob.vel) put(r, FW, ob.fwd) put(r, UP, ob.up) put(r, ANG, ob.angVel)
			r[21] = (oc.boost or 0) / 100
			r[22] = oc.isDemoed and 1 or 0
			r[23] = oc.isOnGround and 1 or 0
			r[24] = hasFlip(oc)
			table.insert(kv, finish(r, invert)) table.insert(names, grp[3])
		end
	end
	local q = table.create(32, 0)
	for i = 1, 24 do q[i] = me[i] end
	for i = 1, 8 do q[24 + i] = prev[i] end

	local qx, qy, qz = q[POS], q[POS + 1], q[POS + 2]
	local th = math.atan2(q[FW], q[FW + 1])
	local ct, st = math.cos(th), math.sin(th)
	for _, r in kv do
		r[POS] -= qx r[POS + 1] -= qy r[POS + 2] -= qz
		for _, i in VECS do
			local x, y = r[i], r[i + 1]
			r[i], r[i + 1] = ct * x - st * y, st * x + ct * y
		end
	end
	return q, kv, names
end

function Nexto.decide(w, prev, invert, beta, pause)
	local q, kv, names = Nexto.observe(w, prev, invert)
	local logits, attn = Nexto.forward(q, kv, pause)
	local idx = Nexto.pick(logits, beta)
	local mx, sum = -math.huge, 0
	for i = 1, 90 do if logits[i] > mx then mx = logits[i] end end
	for i = 1, 90 do sum += math.exp(logits[i] - mx) end
	return {action = Nexto.Actions[idx], index = idx, confidence = math.exp(logits[idx] - mx) / sum,
		attn = attn, names = names, logits = logits, entities = #kv}
end
Nexto.Name = "Nexto"

return Nexto

end
MODULES['turbo'] = function(...)

local RunService = game:GetService("RunService")
local Players = game:GetService("Players")
local Turbo = {}

local GOAL_Y, GOAL_HALF_W, GOAL_H = 5124.25, 892.755, 642.775

function Turbo.findWorld()
	local ok, w = pcall(filtergc, "table", {Keys = {"car", "ball", "pads", "tickBodies"}}, true)
	if ok and type(w) == "table" and type(w.car) == "table" and w.car.body then return w end
end

function Turbo.findPrediction()
	local ok, list = pcall(filtergc, "table", {Keys = {"history", "localIndex", "match", "serverTick"}}, false)
	if not ok or type(list) ~= "table" then return nil end
	local cands = {}
	for _, p in list do
		local m = type(p) == "table" and p.localIndex and p.match
		if type(m) == "table" and type(m.cars) == "table" and m.cars[p.localIndex] then table.insert(cands, {p, m.tick}) end
	end
	if #cands == 0 then return nil end
	task.wait(0.25)
	local best
	for _, c in cands do
		local p = c[1]
		if p.match.tick ~= c[2] and (not best or p.match.tick > best.match.tick) then best = p end
	end
	return best
end

function Turbo.matchView(pred)
	local m, idx = pred.match, pred.localIndex
	local opp, mates = {}, {}
	local function others(wantMates)
		local out = wantMates and mates or opp
		table.clear(out)
		local me = m.cars[idx]
		for i, e in m.cars do
			if i ~= idx and me and e.car and not e.vacant and ((e.team == me.team) == wantMates) then table.insert(out, e.car) end
		end
		return out
	end
	local view = {match = m, prediction = pred, index = idx, isMatch = true}
	function view.isBallScored() return m:isBallScored() end
	return setmetatable(view, {__index = function(_, k)
		if k == "tick" then return m.tick end
		if k == "car" then local e = m.cars[idx] return e and e.car end
		if k == "ball" then return m.ball end
		if k == "pads" then local p = m.pads return (p and p.pads == nil) and {pads = p} or p end
		if k == "opponents" then return others(false) end
		if k == "teammates" then return others(true) end
		if k == "team" then local e = m.cars[idx] return e and e.team end
	end})
end

local pill
function Turbo.mode()
	if not (pill and pill.Parent) then
		pill = nil
		local hud = Players.LocalPlayer.PlayerGui:FindFirstChild("CarSoccerHud")
		local mp = hud and hud:FindFirstChild("ModePill", true)
		local content = mp and mp:FindFirstChild("Content")
		pill = content and content:FindFirstChildWhichIsA("TextLabel")
	end
	return pill and pill.Text or ""
end

local ZERO = {0, 0, 0, 0, 0, 0, 0, 0}
local function apply(c, a)
	c.throttle, c.steer, c.pitch, c.yaw, c.roll = a[1], a[2], a[3], a[4], a[5]
	c.jump, c.boost, c.handbrake = a[6] > 0, a[7] > 0, a[8] > 0
end

local KICKOFF = {}
for _, seg in {
	{44, {1, 0, 0, 0, 0, 0, 1, 0}}, {16, {1, -1, 0, 0, 0, 0, 1, 0}}, {8, {1, 0, 0, 0, 0, 1, 1, 0}},
	{4, {1, 0, 0, 0, 0, 0, 1, 0}}, {4, {1, 0, -0.7, 0.8, 0, 1, 1, 0}}, {52, {1, 0, 1, 0, 0, 0, 1, 0}},
	{40, {1, 0, 0.5, 0, 1, 0, 0, 0}},
} do for _ = 1, seg[1] do table.insert(KICKOFF, seg[2]) end end
Turbo.KICKOFF = KICKOFF

function Turbo.isKickoffTaker(view)
	local m = view.match
	if m.phase ~= "play" or m.kickoffHit then return false end
	local bp = m.ball.body.pos
	if bp.X ~= 0 or bp.Y ~= 0 then return false end
	local me = m.cars[view.index]
	if not me or not me.car then return false end
	local function d(e) local p = e.car.body.pos return math.sqrt(p.X * p.X + p.Y * p.Y) end
	local mine, best = d(me), math.huge
	for _, e in m.cars do if e.car and not e.vacant then best = math.min(best, d(e)) end end
	if math.abs(best - mine) > 10 then return false end
	for i, e in m.cars do
		if i ~= view.index and e.car and not e.vacant and e.team == me.team and math.abs(d(e) - mine) <= 10 then
			local mx, ox = me.car.body.pos.X, e.car.body.pos.X
			local isLeft = if me.team == 0 then ox < mx else ox > mx
			if not isLeft then return false end
		end
	end
	return true
end

local quantize
pcall(function() quantize = require(game:GetService("ReplicatedStorage").Shared.Net.Protocol).quantize end)

function Turbo.driver(opts)
	opts = opts or {}
	local D = {
		on = false, brain = opts.brain, beta = 1, tickSkip = 8, budget = 0.005, invert = false, kickoffs = true,

		autoBudget = true, frameMs = 16.7, lastInferMs = 0,
		action = ZERO, last = nil, stats = nil, onDecision = nil,

		lockstep = opts.lockstep or false, lastTick = -math.huge, deciding = false, waitedTicks = 0,
	}
	local world, origStep, alive = nil, nil, true
	local checkedAt, lookedAt, seenTick = 0, 0, nil
	local frameConn = RunService.Heartbeat:Connect(function(dt) D.frameMs = D.frameMs * 0.9 + math.min(dt, 0.2) * 100 end)
	local lastHit, scored = nil, false

	function D.resetStats()
		D.stats = {
			brain = D.brain and D.brain.Name or "?", startedAt = os.time(), ticks = 0, decisions = 0,
			inferMs = 0, inferMax = 0, latencyTicks = 0, touches = 0, shots = 0, goals = 0, ownGoals = 0,
			distSum = 0, speedSum = 0, airTicks = 0, superTicks = 0, boostTicks = 0, confSum = 0,
			attnBall = 0, attnPads = 0, attnSelf = 0, attnSamples = 0, actions = {}, events = {},
			touchTicks = {}, goalTicks = {},
		}
		if D.brain and D.brain.reset then D.brain.reset() end
	end

	local function onTick(w)
		local s = D.stats
		local car, ball = w.car, w.ball.body
		s.ticks += 1
		s.distSum += (ball.pos - car.body.pos).Magnitude
		s.speedSum += car.body.vel.Magnitude
		if not car.isOnGround then s.airTicks += 1 end
		if car.isSupersonic then s.superTicks += 1 end
		if car.isBoosting then s.boostTicks += 1 end
		if lastHit ~= nil and car.ballHitTick ~= lastHit then
			s.touches += 1
			table.insert(s.touchTicks, s.ticks)

			local v, p, dir = ball.vel, ball.pos, D.invert and -1 or 1
			local kind = "touch"
			if v.Y * dir > 0 then
				local t = (GOAL_Y - p.Y * dir) / (v.Y * dir)
				local x, z = p.X + v.X * t, p.Z + v.Z * t - 325 * t * t
				if t < 4 and math.abs(x) < GOAL_HALF_W and z < GOAL_H + 200 then s.shots += 1 kind = "shot" end
			end
			table.insert(s.events, {t = s.ticks, kind = kind, x = math.floor(p.X), y = math.floor(p.Y), z = math.floor(p.Z),
				speed = math.floor(v.Magnitude)})
		end
		lastHit = car.ballHitTick
		local isScored = w:isBallScored()
		if isScored and not scored then
			local own = (ball.pos.Y > 0) == D.invert
			if own then s.ownGoals += 1 else s.goals += 1 table.insert(s.goalTicks, s.ticks) end
			table.insert(s.events, {t = s.ticks, kind = own and "own goal" or "goal"})
		end
		scored = isScored
	end

	local function unhook()
		if not world then return end
		if world.isMatch then rawset(world.prediction, "step", nil) else rawset(world, "step", nil) end
		world = nil
	end

	local function hookMatch(view)
		if world and world.isMatch and world.prediction == view.prediction then return end
		unhook()
		world = view
		local pred = view.prediction
		local orig = pred.step
		lastHit = view.car and view.car.ballHitTick
		local kickIdx, kickTaker = nil, false
		rawset(pred, "step", function(self, ctrl, ...)
			local driving = D.on and world == view and ctrl ~= nil
			if driving then
				local action = D.action

				if D.kickoffs and D.brain and (D.brain.Name == "Nexto" or D.brain.Name == "Milka" or D.brain.Name == "Milka Beta" or D.brain.Name == "DeadCar" or D.brain.Name == "SSL" or D.brain.Name == "Student") then
					local m = view.match
					if m.phase == "play" and not m.kickoffHit then
						if kickIdx == nil then kickIdx, kickTaker = 0, Turbo.isKickoffTaker(view) end
						kickIdx += 1
						local bp = m.ball.body.pos
						if kickTaker and KICKOFF[kickIdx] and bp.X == 0 and bp.Y == 0 then action = KICKOFF[kickIdx] end
					else
						kickIdx = nil
					end
				end
				apply(ctrl, action)
				if quantize then pcall(quantize, ctrl) end
			elseif D.assist and ctrl ~= nil and world == view and view.match.phase == "play" then
				pcall(D.assist, ctrl, view)
				if quantize then pcall(quantize, ctrl) end
			end
			if D.tap and ctrl ~= nil and world == view and view.match.phase == "play" then pcall(D.tap, ctrl, view) end
			local r = table.pack(orig(self, ctrl, ...))
			if driving and D.stats then pcall(onTick, view) end
			return table.unpack(r, 1, r.n)
		end)
	end

	local function hook(w)
		if world == w then return end
		unhook()
		world = w
		origStep = getmetatable(w).__index.step
		lastHit = w.car.ballHitTick
		rawset(w, "step", function(self, ...)
			local driving = D.on and self == world
			if driving and D.lockstep and not D.matchMode and D.brain and (D.deciding or self.tick - D.lastTick >= D.tickSkip) then
				D.waitedTicks += 1
				return
			end
			if driving then apply(self.car.controls, D.action) elseif D.assist and self == world then pcall(D.assist, self.car.controls, self) end
			if D.tap and self == world then pcall(D.tap, self.car.controls, self) end
			local r = table.pack(origStep(self, ...))
			if driving and D.stats then pcall(onTick, self) end
			return table.unpack(r, 1, r.n)
		end)
	end

	function D.world() return world end

	function D.attach()
		local p = Turbo.findPrediction()
		if p then
			local view = Turbo.matchView(p)
			hookMatch(view)
			if not D.matchMode and D.brain and D.brain.resetPads then D.brain.resetPads() end
			D.matchMode = true
			D.invert = view.team == 1
		else
			local w = Turbo.findWorld()
			if not w then return false, "Could not find the game's physics world" end
			hook(w)
			if D.matchMode and D.brain and D.brain.resetPads then D.brain.resetPads() end
			D.matchMode = false
			D.invert = D.offlineInvert or false
		end
		if not D.stats then D.resetStats() end
		return true
	end

	function D.setOn(v)
		if v then
			local ok, why = D.attach()
			if not ok then D.on = false return false, why end
		end
		D.on = v and true or false
		D.waiting = false
		if not D.on and world then apply(world.car.controls, ZERO) D.action = ZERO end
		return true
	end

	function D.setBrain(b)
		D.brain = b
		D.tickSkip = b and b.tickSkip or 8
		D.action = ZERO
		if b and b.reset then b.reset() end
	end

	task.spawn(function()
		while alive do
			task.wait(0.25)
			if (D.on or D.assistWanted) and os.clock() - checkedAt > 1 then
				checkedAt = os.clock()

				local stale = not world or world.tick == seenTick
				seenTick = world and world.tick
				if stale or os.clock() - lookedAt > 3 then
					lookedAt = os.clock()
					local ok = D.attach()
					D.waiting = not ok
				end
			end
		end
	end)

	task.spawn(function()
		while alive do
			RunService.Heartbeat:Wait()
			if world and world.tick < D.lastTick then D.lastTick = -math.huge end
			if D.brain then D.tickSkip = D.brain.tickSkip or 8 end
			if D.on and world and D.brain and world.tick - D.lastTick >= D.tickSkip then
				local obsTick = world.tick
				D.lastTick = obsTick
				D.deciding = true
				local ok, err = pcall(function()
					local spent, sliceStart = 0, os.clock()
					local budget = D.budget
					if D.autoBudget and not (D.lockstep and not D.matchMode) then

						local target = D.tickSkip / 120 * 1000
						local frames = math.max(1, math.floor(target / math.max(D.frameMs, 1)) - 1)
						budget = math.clamp(D.lastInferMs / frames / 1000 * 1.15, D.budget, 0.030)
					end
					local res = D.brain.decide(world, D.action, D.invert, D.beta, function()
						if os.clock() - sliceStart > budget then
							spent += os.clock() - sliceStart
							RunService.Heartbeat:Wait()
							sliceStart = os.clock()
						end
					end)
					spent += os.clock() - sliceStart
					D.lastInferMs = spent * 1000
					if not D.on then return end
					D.action, D.last = res.action, res
					local s = D.stats
					if s then
						s.decisions += 1
						s.inferMs += spent * 1000
						s.inferMax = math.max(s.inferMax, spent * 1000)
						s.latencyTicks += world.tick - obsTick
						s.confSum += res.confidence or 0
						s.actions[res.index] = (s.actions[res.index] or 0) + 1
						if res.attn and res.names then
							s.attnSamples += 1
							for j, n in res.names do
								local a = res.attn[j]
								if n == "ball" then s.attnBall += a elseif n == "you" then s.attnSelf += a else s.attnPads += a end
							end
						end
					end
					if D.onDecision then D.onDecision(D) end
				end)
				D.deciding = false
				if not ok then warn("[Milka] decision failed: " .. tostring(err)) task.wait(0.5) end
			end
		end
	end)

	function D.summary()
		local s = D.stats
		if not s or s.ticks == 0 then return nil end
		local secs = s.ticks / 120
		local gaps, prev = {}, 0
		for _, t in s.goalTicks do table.insert(gaps, (t - prev) / 120) prev = t end
		local distinct = 0
		for _ in s.actions do distinct += 1 end
		return {
			brain = s.brain, seconds = secs, decisions = s.decisions, decisionsPerSec = s.decisions / secs,
			inferMsAvg = s.decisions > 0 and s.inferMs / s.decisions or 0, inferMsMax = s.inferMax,
			latencyMsAvg = s.decisions > 0 and s.latencyTicks / s.decisions / 120 * 1000 or 0,
			touches = s.touches, touchesPerMin = s.touches / secs * 60, shots = s.shots, goals = s.goals,
			ownGoals = s.ownGoals, goalsPerMin = s.goals / secs * 60, shotAccuracy = s.shots > 0 and s.goals / s.shots or 0,
			firstTouchSec = s.touchTicks[1] and s.touchTicks[1] / 120 or nil, secondsPerGoal = gaps,
			avgBallDist = s.distSum / s.ticks, avgSpeed = s.speedSum / s.ticks,
			airPct = s.airTicks / s.ticks * 100, supersonicPct = s.superTicks / s.ticks * 100,
			boostPct = s.boostTicks / s.ticks * 100, avgConfidence = s.decisions > 0 and s.confSum / s.decisions or 0,
			distinctActions = distinct,
			attention = s.attnSamples > 0 and {ball = s.attnBall / s.attnSamples, self = s.attnSelf / s.attnSamples,
				pads = s.attnPads / s.attnSamples} or nil,
		}
	end

	function D.destroy()
		alive = false
		D.setOn(false)
		unhook()
		frameConn:Disconnect()
	end

	return D
end

return Turbo

end
MODULES['ripple'] = function(...)
return function(Nexto)
local Ripple = (function()

local Ripple = {}
Ripple.__index = Ripple

local SQRT2PI = math.sqrt(2 / math.pi)
local SQRT32 = math.sqrt(32)
local EPS = 1e-5

local function clamp(x, lo, hi)
	return math.max(lo, math.min(hi, x))
end

local function dot3(a, b)
	return a.x * b.x + a.y * b.y + a.z * b.z
end

local function add3(a, b)
	return vector.create(a.x + b.x, a.y + b.y, a.z + b.z)
end

local function sub3(a, b)
	return vector.create(a.x - b.x, a.y - b.y, a.z - b.z)
end

local function mul3(a, k)
	return vector.create(a.x * k, a.y * k, a.z * k)
end

local function mag3(a)
	return math.sqrt(dot3(a, a))
end

local function safeUnit(a)
	local m = mag3(a)
	if m < 1e-8 then
		return vector.create(0, 0, 0)
	end
	return mul3(a, 1 / m)
end

local function local3(v, rot)
	return { dot3(v, rot.forward), dot3(v, rot.right), dot3(v, rot.up) }
end

local function put3(out, at, v)
	out[at], out[at + 1], out[at + 2] = v.x, v.y, v.z
end

local function copyArray(a)
	local out = table.create(#a)
	for i = 1, #a do out[i] = a[i] end
	return out
end

local function zeroes(n)
	local out = table.create(n, 0)
	for i = 1, n do out[i] = 0 end
	return out
end

local function erf(x)
	if math.erf then
		return math.erf(x)
	end

	local ax = math.abs(x)
	local t = 1 / (1 + 0.3275911 * ax)
	local y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * math.exp(-ax * ax)
	return x < 0 and -y or y
end

local function gelu(x)
	return 0.5 * x * (1 + erf(x / math.sqrt(2)))
end

local function linear(x, layer, ctx)
	local input, output = layer.input, layer.output
	local w, b = layer.w, layer.b
	local y = table.create(output, 0)
	for j = 1, output do y[j] = b[j] end
	for i = 1, input do
		local xi = x[i]
		if xi ~= 0 then
			local base = (i - 1) * output
			for j = 1, output do y[j] = y[j] + xi * w[base + j] end
		end
		if ctx and i % 16 == 0 then ctx:yieldIfNeeded() end
	end
	return y
end

local function layerNorm(x, weight, bias)
	local mean = 0
	for i = 1, #x do mean += x[i] end
	mean /= #x
	local variance = 0
	for i = 1, #x do
		local d = x[i] - mean
		variance += d * d
	end
	variance /= #x
	local scale = 1 / math.sqrt(variance + EPS)
	local y = table.create(#x, 0)
	for i = 1, #x do y[i] = (x[i] - mean) * scale * weight[i] + bias[i] end
	return y
end

local function mlp(x, layers, ctx)
	for i, layer in ipairs(layers) do
		x = linear(x, layer, ctx)
		if i < #layers then
			for j = 1, #x do x[j] = gelu(x[j]) end
		end
	end
	return x
end

local function row(flat, start, length)
	local out = table.create(length)
	for i = 1, length do out[i] = flat[start + i - 1] end
	return out
end

local function append(out, values)
	for i = 1, #values do out[#out + 1] = values[i] end
end

local function softmax(values)
	local maxValue = -math.huge
	for i = 1, #values do maxValue = math.max(maxValue, values[i]) end
	local total = 0
	for i = 1, #values do
		values[i] = math.exp(values[i] - maxValue)
		total += values[i]
	end
	if total == 0 then return values end
	for i = 1, #values do values[i] /= total end
	return values
end

local function applyProjection(x, weights, bias, ctx)
	return linear(x, { input = 128, output = 128, w = weights, b = bias }, ctx)
end

local function attention(q, kv, mask, layer, ctx)
	local q0 = copyArray(q)
	local qn = layerNorm(q, layer.q_norm_w, layer.q_norm_b)
	local active, kvn, kProjected, vProjected = {}, {}, {}, {}
	for i = 1, #kv do
		if not mask[i] then
			active[#active + 1] = i
			kvn[i] = layerNorm(kv[i], layer.kv_norm_w, layer.kv_norm_b)
		end
	end
	local qProjected = applyProjection(qn, layer.q_w, layer.q_b, ctx)
	for _, i in ipairs(active) do
		kProjected[i] = applyProjection(kvn[i], layer.k_w, layer.k_b, ctx)
		vProjected[i] = applyProjection(kvn[i], layer.v_w, layer.v_b, ctx)
	end
	local attended = table.create(128, 0)
	for head = 1, 4 do
		local scores = {}
		for n, token in ipairs(active) do
			local sum = 0
			for d = 1, 32 do
				local qIndex = (head - 1) * 32 + d
				sum = sum + qProjected[qIndex] * kProjected[token][qIndex]
			end
			scores[n] = sum / SQRT32
		end
		softmax(scores)
		for d = 1, 32 do
			local sum = 0
			for n, token in ipairs(active) do
				sum = sum + scores[n] * vProjected[token][(head - 1) * 32 + d]
			end
			attended[(head - 1) * 32 + d] = sum
		end
	end

	local projected = applyProjection(attended, layer.out_w, layer.out_b, ctx)
	local residual = table.create(128)
	for i = 1, 128 do residual[i] = q0[i] + projected[i] end
	local ff = layerNorm(residual, layer.qkv_norm_w, layer.qkv_norm_b)
	ff = linear(ff, { input = 128, output = 512, w = layer.mlp_w1, b = layer.mlp_b1 }, ctx)
	for i = 1, 512 do ff[i] = gelu(ff[i]) end
	ff = linear(ff, { input = 512, output = 128, w = layer.mlp_w2, b = layer.mlp_b2 }, ctx)
	for i = 1, 128 do residual[i] += ff[i] end
	return residual
end

local function argmax(values)
	local best, bestValue = 1, -math.huge
	for i = 1, #values do
		if values[i] > bestValue then best, bestValue = i, values[i] end
	end
	return best
end

local function makeActionTable()
	local actions = {}
	local throttleBins = { -1, 0, 0.5, 1 }
	local steerBins = { -1, -0.5, 0, 0.5, 1 }
	local torqueBins = { -1, -0.5, 0, 0.5, 1 }
	local function push(a) actions[#actions + 1] = a end
	for _, throttle in ipairs(throttleBins) do
		for _, steer in ipairs(steerBins) do
			for boost = 0, 1 do
				for handbrake = 0, 1 do
					if boost == 0 or throttle == 1 then
						push({ throttle, steer, 0, steer, 0, 0, boost, handbrake })
					end
				end
			end
		end
	end
	for _, pitch in ipairs(torqueBins) do
		for _, yaw in ipairs(torqueBins) do
			for _, roll in ipairs(torqueBins) do
				if not (pitch == 0 and roll == 0 and (yaw == -1 or yaw == -0.5 or yaw == 0 or yaw == 0.5 or yaw == 1)) then
					local magnitude = math.max(math.abs(pitch), math.abs(yaw), math.abs(roll))
					if magnitude >= 1 then
						for boost = 0, 1 do
							push({ boost, yaw, pitch, yaw, roll, 0, boost, 0 })
						end
					end
				end
			end
		end
	end

	for boost = 0, 1 do
		push({ boost, 0, 0, 0, 0, 1, boost, 1 })
	end
	for i = 0, 15 do
		local angle = i * math.pi / 8
		local pitch, roll = math.sin(angle), math.cos(angle)
		local magnitude = math.max(math.abs(pitch), math.abs(roll))
		pitch, roll = pitch / magnitude, roll / magnitude
		for boost = 0, 1 do
			push({ boost, 0, pitch, 0, roll, 1, boost, 1 })
		end
	end
	assert(#actions == 276, "Ripple action table must contain 276 actions")
	return actions
end

local ACTIONS = makeActionTable()

function Ripple.new(options)
	assert(options and options.model, "Ripple.new requires the generated v1.1 model module")
	assert(options.getLive, "Ripple.new requires getLive()")
	assert(options.stateOf, "Ripple.new requires stateOf(car)")
	local self = setmetatable({
		model = options.model,
		getLive = options.getLive,
		stateOf = options.stateOf,
		getPath = options.getPath or function() return {} end,
		decisionEvery = options.decisionEvery or 8,
		budget = options.budget or 0.0015,
		maxJobSeconds = options.maxJobSeconds or 0.20,
		action = { 0, 0, 0, 0, 0, 0, 0, 0 },
		nextDecision = 0,
		job = nil,
		jobStarted = 0,
		spent = 0,
		deadline = 0,
		queues = {},
		previous = {},
		players = {},
		boostTimers = table.create(34, 0),
	}, Ripple)
	for i = 1, 34 do self.boostTimers[i] = 0 end
	return self
end

function Ripple:yieldIfNeeded()
	if self.pauseFn then self.pauseFn() end
end

function Ripple:carKey(entry)
	return tostring(entry.index or entry.id or entry.car)
end

function Ripple:queueFor(entry)
	local key = self:carKey(entry)
	local q = self.queues[key]
	if not q then
		q = {}
		for i = 1, 6 do q[i] = zeroes(8) end
		self.queues[key] = q
	end
	return q
end

function Ripple:updateBoostTimers(live)
	for i = 1, 34 do
		local p = live.pads and live.pads[i]
		local active = p and (p.active == true or p.isActive == true or p.enabled == true)
		if active then self.boostTimers[i] = 0 else self.boostTimers[i] = math.max(self.boostTimers[i], 0.1) end
	end
end

local BOOST_LOCATIONS = {
	{0,-4240,70},{-1792,-4184,70},{1792,-4184,70},{-3072,-4096,73},{3072,-4096,73},
	{-940,-3308,70},{940,-3308,70},{0,-2816,70},{-3584,-2484,70},{3584,-2484,70},
	{-1788,-2300,70},{1788,-2300,70},{-2048,-1036,70},{0,-1024,70},{2048,-1036,70},
	{-3584,0,73},{-1024,0,70},{1024,0,70},{3584,0,73},{-2048,1036,70},
	{0,1024,70},{2048,1036,70},{-1788,2300,70},{1788,2300,70},
	{-3584,2484,70},{3584,2484,70},{0,2816,70},{-940,3310,70},{940,3308,70},
	{-3072,4096,73},{3072,4096,73},{-1792,4184,70},{1792,4184,70},{0,4240,70},
}

function Ripple:ballSlices(live)
	local ball = live.ball.body
	local current = ball.pos
	local path = self.getPath() or {}
	local slices = {}
	for i = 0, 5 do
		local p = current
		if i > 0 then
			local wanted = i
			local nearest, distance = nil, math.huge
			for _, point in ipairs(path) do
				local d = math.abs((point.t or 0) - wanted)
				if d < distance then nearest, distance = point, d end
			end
			if nearest then p = nearest.pos end
		end
		local v = ball.vel
		local av = ball.angVel
		slices[#slices + 1] = { pos = p, vel = v, angVel = av }
	end
	return slices
end

function Ripple:rawPlayers(live)
	local out = {}
	for _, entry in ipairs(live.cars or {}) do
		local st = self.stateOf(entry.car)
		local boost = st.boost or 0
		if boost > 2 then boost /= 100 end
		local q = self:queueFor(entry)
		local action = q[6]
		local key = self:carKey(entry)
		local last = self.previous[key] or { onGround = st.isOnGround }
		local airborne = not st.isOnGround
		local car = {
			entry = entry, state = st, boost = clamp(boost, 0, 2), queue = q,
			hasJump = airborne or not last.onGround,
			hasFlip = not st.hasDoubleJumped,
			boostTime = action[7] > 0 and math.min((last.boostTime or 0) + 4, 12) or 0,
			jumpTime = airborne and math.min((last.jumpTime or 0) + 4, 24) or 0,
			airTime = airborne and math.min((last.airTime or 0) + 4, 150) or 0,
			flipTime = st.isFlipping and math.min((last.flipTime or 0) + 4, 120) or 0,
			handbrake = action[8] > 0 and math.min((last.handbrake or 0) + 1 / 6, 1) or math.max((last.handbrake or 0) - 1 / 30, 0),
			flipDir = last.flipDir or { 0, 0 },
		}
		self.previous[key] = {
			onGround = st.isOnGround, boostTime = car.boostTime, jumpTime = car.jumpTime,
			airTime = car.airTime, flipTime = car.flipTime, handbrake = car.handbrake,
			flipDir = car.flipDir,
		}
		out[#out + 1] = car
	end
	return out
end

function Ripple:buildObservation(live)
	self:updateBoostTimers(live)
	local cars = self:rawPlayers(live)
	local me = live.me
	if not me then return nil end
	local meIndex
	for i, car in ipairs(cars) do if car.entry == me then meIndex = i break end end
	if not meIndex then return nil end
	local ordered = { cars[meIndex] }
	for i, car in ipairs(cars) do if i ~= meIndex then ordered[#ordered + 1] = car end end
	local origin = ordered[1].state
	local rot = origin.rot
	local ballSlices = self:ballSlices(live)
	local players = table.create(6 * 32, 0)
	local others = table.create(5 * 21, 0)
	local balls = table.create(6 * 9, 0)
	local actions = table.create(6 * 8, 0)
	local boosts = table.create(34 * 5, 0)
	local team = ordered[1].entry.team or 0

		local function playerRaw(car, target, isSelf)
			local st = car.state
			local relPos = sub3(st.pos, origin.pos)
			local relVel = sub3(st.vel, origin.vel)
			local p, v, av, fwd, up
			if isSelf then
				-- FIX: own car in field coordinates (otherwise its position is always 0,0,0)
				local function world(a) return { a.x, a.y, a.z } end
				p, v, av = world(st.pos), world(st.vel), world(st.angVel)
				fwd, up = world(st.rot.forward), world(st.rot.up)
			else
				p, v, av = local3(relPos, rot), local3(relVel, rot), local3(st.angVel, rot)
				fwd, up = local3(st.rot.forward, rot), local3(st.rot.up, rot)
			end
			local base = target
			put3(base, 1, vector.create(p[1], p[2], p[3]))
			put3(base, 4, vector.create(v[1], v[2], v[3]))
			put3(base, 7, vector.create(av[1], av[2], av[3]))
			put3(base, 10, vector.create(fwd[1], fwd[2], fwd[3]))
			put3(base, 13, vector.create(up[1], up[2], up[3]))
			base[16] = 2 * car.entry.team - 1
			base[17] = st.isDemoed and 3 or 0
			base[18] = st.isOnGround and 1 or 0
			base[19] = car.hasJump and 1 or 0
			base[20] = car.hasFlip and 1 or 0
			base[21] = car.boost
			base[22] = car.boostTime
			base[23] = car.jumpTime
			base[24] = car.airTime
			base[25] = car.flipTime
			base[26] = car.handbrake
			base[27], base[28] = car.flipDir[1], car.flipDir[2]
			base[29] = 0
			base[30] = (ballSlices[1].pos.x == 0 and ballSlices[1].pos.y == 0) and 1 or 0
			base[31], base[32] = 0, 0
		end

	local current = table.create(32, 0)
	playerRaw(ordered[1], current, true)
	for i = 1, 32 do current[i] = current[i] / ({2300,2300,2300,2300,2300,2300,6,6,6,1,1,1,1,1,1,1,3,1,1,1,1,12,24,150,120,1,1,1,1,1,1,1})[i] end
	for i = 1, 32 do players[i] = current[i] end

	for i = 2, 6 do
		local base = table.create(32, 0)
		if ordered[i] then playerRaw(ordered[i], base) end
		for j = 1, 32 do
			local div = ({2300,2300,2300,2300,2300,2300,6,6,6,1,1,1,1,1,1,1,3,1,1,1,1,12,24,150,120,1,1,1,1,1,1,1})[j]
			base[j] = base[j] / div
		end
		for j = 1, 21 do
			players[(i - 1) * 32 + j] = base[j]
			others[(i - 2) * 21 + j] = base[j]
		end
	end

	for i, slice in ipairs(ballSlices) do
		local p = local3(sub3(slice.pos, origin.pos), rot)
		local v = local3(sub3(slice.vel, origin.vel), rot)
		local av = local3(slice.angVel, rot)
		local at = (i - 1) * 9 + 1
		balls[at], balls[at+1], balls[at+2] = p[1]/2300, p[2]/2300, p[3]/2300
		balls[at+3], balls[at+4], balls[at+5] = v[1]/2300, v[2]/2300, v[3]/2300
		balls[at+6], balls[at+7], balls[at+8] = av[1]/6, av[2]/6, av[3]/6
	end

	local q = ordered[1].queue
	for step = 1, 6 do
		for j = 1, 8 do actions[(step - 1) * 8 + j] = q[7 - step][j] end -- FIX: most recent first
	end
	for i, loc in ipairs(BOOST_LOCATIONS) do
		local p = local3(sub3(vector.create(loc[1], loc[2], loc[3]), origin.pos), rot)
		local at = (i - 1) * 5 + 1
		boosts[at], boosts[at+1], boosts[at+2] = p[1]/2300, p[2]/2300, p[3]/2300
		boosts[at+3] = loc[3] > 72 and 1 or 0.12
		boosts[at+4] = self.boostTimers[i] / 10
	end

	if team == 1 then
		local invTeam = {-1,-1,1,-1,-1,1,-1,-1,1,-1,-1,1,-1,-1,1,-1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1}
		for i = 1, 32 do players[i] *= invTeam[i] end
		for i = 1, 5 do for j = 16, 21 do others[(i-1)*21+j] *= invTeam[j] end end
	end
	if players[1] < 0 then
		local invSide = {-1,1,1,-1,1,1,1,-1,-1,1,-1,1,1,-1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1}
		local invRel = {1,-1,1,1,-1,1,-1,1,-1,1,-1,1,1,-1,1,1,1,1,1,1,1}
		for i = 1, 32 do players[i] *= invSide[i] end
		for i = 1, 5 do for j = 1, 21 do others[(i-1)*21+j] *= invRel[j] end end
		local invBall = {1,-1,1,1,-1,1,-1,1,-1}
		for i = 1, 54 do balls[i] *= invBall[((i-1)%9)+1] end
		for i = 1, 34 do
			boosts[(i-1)*5+1] *= 1
			boosts[(i-1)*5+2] *= -1
			boosts[(i-1)*5+3] *= 1
		end
		for i = 1, #actions do actions[i] *= ({1,-1,1,-1,-1,1,1,1})[((i-1)%8)+1] end
		players[30] *= -1
		players[31] = 1
	end
	return { main = players, others = others, ball = balls, actions = actions, boosts = boosts }
end

function Ripple:forward(obs)
	local m = self.model
	local main = row(obs.main, 1, 30)
	local q = mlp(main, m.processors.main, self)
	local kv, mask = {}, {}
	for i = 1, 5 do
		local start = (i - 1) * 21 + 1
		local masked = obs.others[start + 15] == 0
		mask[#mask + 1] = masked
		if masked then
			kv[#kv + 1] = false
		else
			kv[#kv + 1] = mlp(row(obs.others, start, 21), m.processors.others, self)
		end
	end
	kv[#kv + 1] = mlp(obs.ball, m.processors.ball, self)
	mask[#mask + 1] = false
	kv[#kv + 1] = mlp(obs.actions, m.processors.actions, self)
	mask[#mask + 1] = false
	local boostTokens = {}
	for i = 1, 34 do boostTokens[i] = mlp(row(obs.boosts, (i - 1) * 5 + 1, 5), m.processors.boosts, self) end
	local boostMax = table.create(128, -math.huge)
	for i = 1, 34 do
		for j = 1, 128 do
			boostMax[j] = math.max(boostMax[j], boostTokens[i][j])
			if j % 32 == 0 then self:yieldIfNeeded() end
		end
	end
	kv[#kv + 1] = boostMax
	mask[#mask + 1] = false
	for _, layer in ipairs(m.layers) do q = attention(q, kv, mask, layer, self) end
	q = layerNorm(q, m.state_norm_w, m.state_norm_b)
	local logits = table.create(276, 0)
	for action = 1, 276 do
		local sum = 0
		for i = 1, 128 do
			sum += q[i] * m.action_embeddings[(i - 1) * 276 + action]
			if i % 32 == 0 then self:yieldIfNeeded() end
		end
		logits[action] = sum
		if action % 8 == 0 then self:yieldIfNeeded() end
	end
	if obs.main[31] > 0.5 then
		local reordered = table.create(276)
		for i = 1, 276 do reordered[i] = logits[m.invert_map[i] + 1] end
		logits = reordered
	end
	return argmax(logits), logits
end

function Ripple:pushAction(entry, action)
	local q = self:queueFor(entry)
	table.remove(q, 1)
	q[#q + 1] = copyArray(action)
end

Ripple.ACTIONS = ACTIONS

return Ripple
end)()

	local readf = buffer.readf32
	local ACTIONS = Ripple.ACTIONS
	local Brain = {Name = "Ripple", trackActions = true, Total = 1054740, tickSkip = 4} -- FIX: decides every 4 ticks
	local model, engine, liveNow
	local pathNow = {}
	local GROUPS = {"main", "others", "ball", "actions", "boosts"}
	local DIMS = {main = {{30, 128}, {128, 128}, {128, 128}, {128, 128}}, others = {{21, 128}, {128, 128}, {128, 128}, {128, 128}}, ball = {{54, 128}, {128, 128}, {128, 128}, {128, 128}}, actions = {{48, 128}, {128, 128}, {128, 128}, {128, 128}}, boosts = {{5, 32}, {32, 32}, {32, 32}, {32, 128}}}
	local LAYER_KEYS = {{"q_w", 16384}, {"k_w", 16384}, {"v_w", 16384}, {"q_b", 128}, {"k_b", 128}, {"v_b", 128}, {"out_w", 16384}, {"out_b", 128}, {"q_norm_w", 128}, {"q_norm_b", 128}, {"kv_norm_w", 128}, {"kv_norm_b", 128}, {"qkv_norm_w", 128}, {"qkv_norm_b", 128}, {"mlp_w1", 65536}, {"mlp_b1", 512}, {"mlp_w2", 65536}, {"mlp_b2", 128}}

	local function stateOf(car)
		local b = car.body
		return {
			pos = b.pos, vel = b.vel, angVel = b.angVel, rot = {forward = b.fwd, right = b.right, up = b.up},
			boost = car.boost, isOnGround = car.isOnGround, isFlipping = car.isFlipping,
			hasFlipped = car.hasFlipped, hasDoubleJumped = car.hasDoubleJumped, isDemoed = car.isDemoed,
		}
	end
	Brain.stateOf = stateOf

	local function b64decode(s)
		local map = {}
		local chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
		for i = 1, 64 do map[string.byte(chars, i)] = i - 1 end
		s = s:gsub("[^%w%+/=]", "")
		local n = #s
		local out = buffer.create(n // 4 * 3 + 3)
		local o = 0
		for i = 1, n, 4 do
			local a, b, c, d = string.byte(s, i, i + 3)
			local x = map[a] * 262144 + map[b] * 4096 + (map[c] or 0) * 64 + (map[d] or 0)
			buffer.writeu8(out, o, x // 65536) o = o + 1
			if c ~= 61 then buffer.writeu8(out, o, (x // 256) % 256) o = o + 1 end
			if d ~= 61 then buffer.writeu8(out, o, x % 256) o = o + 1 end
		end
		return out
	end

	function Brain.reset()
		if not model then return end
		engine = Ripple.new({
			model = model,
			getLive = function() return liveNow end,
			stateOf = stateOf,
			getPath = function() return pathNow end,
		})
	end

	function Brain.setModel(m)
		model = m
		Brain.reset()
	end

	function Brain.load(b64)
		local dec = (crypt and crypt.base64decode) or base64_decode
		local buf
		if dec then
			local ok, bytes = pcall(dec, b64)
			if ok and type(bytes) == "string" then buf = buffer.fromstring(bytes) end
		end
		if not buf then buf = b64decode(b64) end
		assert(buffer.len(buf) >= Brain.Total * 4, "Ripple weights file is too small or damaged")
		local off = 0
		local function take(n)
			local t = table.create(n, 0)
			for i = 1, n do
				t[i] = readf(buf, off)
				off = off + 4
			end
			return t
		end
		local m = {version = "v1.1", processors = {}, layers = {}, heads = 4, embedding_dim = 128, action_count = 276}
		for _, g in GROUPS do
			local list = {}
			for i, d in DIMS[g] do list[i] = {input = d[1], output = d[2], w = take(d[1] * d[2]), b = take(d[2])} end
			m.processors[g] = list
		end
		for li = 1, 4 do
			local L = {}
			for _, k in LAYER_KEYS do L[k[1]] = take(k[2]) end
			m.layers[li] = L
		end
		m.action_embeddings = take(35328)
		m.invert_map = take(276)
		m.state_norm_w = take(128)
		m.state_norm_b = take(128)
		assert(off == Brain.Total * 4, "Ripple weights layout mismatch")
		Brain.setModel(m)
		return Brain
	end

	function Brain.buildLive(w)
		if w.isMatch then
			local m = w.match
			local cars = {}
			for _, e in m.cars do
				if not e.vacant then table.insert(cars, e) end
			end
			local pl = m.pads
			local idx = w.prediction.localIndex
			return {cars = cars, ball = m.ball, pads = pl and (pl.pads or pl) or {}, tick = m.tick, me = idx and m.cars[idx]}
		end
		local me = {car = w.car, team = 0, index = 1}
		return {cars = {me}, ball = w.ball, pads = w.pads and w.pads.pads or {}, tick = w.tick, me = me}
	end

	function Brain.decide(w, prev, invert, beta, pause)
		if not engine then Brain.reset() end
		local live = Brain.buildLive(w)
		if not live or not live.me then return {action = prev, index = 1, confidence = 0, entities = 0} end
		liveNow = live
		pathNow = Brain.pathProvider and Brain.pathProvider(live) or {}
		engine.pauseFn = pause
		local obs = engine:buildObservation(live)
		if not obs then return {action = prev, index = 1, confidence = 0, entities = 0} end
		local idx, logits = engine:forward(obs)
		if beta and beta < 1 then idx = Nexto.pick(logits, beta) end
		local mx, sum = -math.huge, 0
		for i = 1, #logits do if logits[i] > mx then mx = logits[i] end end
		for i = 1, #logits do sum = sum + math.exp(logits[i] - mx) end
		local action = ACTIONS[idx]
		if Brain.trackActions then engine:pushAction(live.me, action) end
		return {action = action, index = idx, confidence = math.exp(logits[idx] - mx) / sum, entities = 0}
	end

	return Brain
end

end
MODULES['deadcar'] = function(...)

-- Milka : Nexto on the ground (Rolv-Arild, CC BY-NC-SA 4.0) + aerial pilot (air dribble, reset)
return function(Nexto)
	local DeadCar = {Name = "Milka", tickSkip = 4}
	local AIR_B64 = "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"
	local net

	local function b64decode(s)
		local map = {}
		local chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
		for i = 1, 64 do map[string.byte(chars, i)] = i - 1 end
		local out = buffer.create(#s // 4 * 3 + 3)
		local o = 0
		for i = 1, #s, 4 do
			local a, b, c, d = string.byte(s, i, i + 3)
			local x = map[a] * 262144 + map[b] * 4096 + (map[c] or 0) * 64 + (map[d] or 0)
			buffer.writeu8(out, o, x // 65536) o += 1
			if c ~= 61 then buffer.writeu8(out, o, (x // 256) % 256) o += 1 end
			if d ~= 61 then buffer.writeu8(out, o, x % 256) o += 1 end
		end
		return out
	end

	local function loadNet()
		if net then return end
		local buf, off = b64decode(AIR_B64), 0
		local function take(n)
			local t = table.create(n, 0)
			for i = 1, n do t[i] = buffer.readf32(buf, off) off += 4 end
			return t
		end
		net = {}
		for i, d in {{31, 128}, {128, 128}, {128, 13}} do
			net[i] = {nin = d[1], nout = d[2], w = take(d[1] * d[2]), b = take(d[2])}
		end
	end

	local function forward(x)
		for l = 1, 3 do
			local L = net[l]
			local y = table.create(L.nout, 0)
			for o = 1, L.nout do
				local s, base = L.b[o], (o - 1) * L.nin
				for i = 1, L.nin do s += L.w[base + i] * x[i] end
				y[o] = l < 3 and math.tanh(s) or s
			end
			x = y
		end
		return x
	end

	-- m = -1 for the orange team: the network always attacks towards +Y
	function DeadCar.observe(car, ball, m)
		local b = car.body
		local function V(v) return vector.create(v.X * m, v.Y * m, v.Z) end
		local p, v, w = V(b.pos), V(b.vel), V(b.angVel)
		local F, R, U = V(b.fwd), V(b.right), V(b.up)
		local bp, bv = V(ball.pos), V(ball.vel)
		local o = {}
		local function push3(a, b_, c) o[#o + 1] = a o[#o + 1] = b_ o[#o + 1] = c end
		local function loc(a, k) push3(vector.dot(F, a) / k, vector.dot(R, a) / k, vector.dot(U, a) / k) end
		loc(bp - p, 600) loc(bv - v, 1000) loc(v, 2300) loc(w, 5.5)
		push3(F.x, F.y, F.z) push3(R.x, R.y, R.z) push3(U.x, U.y, U.z)
		push3(p.x / 4096, p.y / 5120, p.z / 1000)
		loc(vector.create(0, 5250, 350) - bp, 6000)
		local noFlip = car.hasDoubleJumped or car.hasFlipped or (car.hasJumped and (car.airTimeSinceJump or 0) > 1.25)
		o[#o + 1] = (car.boost or 0) / 100
		o[#o + 1] = noFlip and 0 or 1
		o[#o + 1] = car.hasJumped and 1 or 0
		o[#o + 1] = car.isFlipping and 1 or 0
		return o
	end

	function DeadCar.air(car, ball, m)
		loadNet()
		local l = forward(DeadCar.observe(car, ball, m))
		local a, j = {}, 0
		for h, n in {3, 3, 3, 2, 2} do
			local best = 1
			for i = 2, n do if l[j + i] > l[j + best] then best = i end end
			a[h] = best - 1
			j += n
		end
		return {1, 0, a[1] - 1, a[2] - 1, a[3] - 1, a[5], a[4], 0}
	end

	-- DeadCar.pro (Milka Beta only): predicts the ball, commits to aerials and keeps flying next to the side walls
	local function minBoost(normal) return DeadCar.pro and 40 or normal end

	local calls, jumpAt, groundAct, groundPrev = 0, nil, nil, {0, 0, 0, 0, 0, 0, 0, 0}
	local flying, flew = false, false

	-- the aerial pilot only takes over in situations close to its training
	local function canFly(car, ball, m)
		local p, bp = car.body.pos, ball.pos
		local dist = (bp - p).Magnitude
		if bp.Z < 250 or p.Z < 40 or p.Z > 1800 or car.isDemoed then return false end
		local side = DeadCar.pro and 4060 or 3950
		if math.abs(p.X) > side or math.abs(bp.X) > side or math.abs(p.Y) > 5000 then return false end
		if (car.boost or 0) < (flying and 1 or 20) then return false end
		-- stay behind the ball (own goal side), otherwise give up
		if (p.Y - bp.Y) * m > (flying and 350 or 100) then return false end
		return dist < (flying and 1500 or 1100)
	end

	-- land cleanly on the wheels
	local function recover(car)
		local b = car.body
		local f = Vector3.new(b.vel.X, b.vel.Y, 0)
		if f.Magnitude < 300 then f = Vector3.new(b.fwd.X, b.fwd.Y, 0) end
		if f.Magnitude < 0.05 then f = Vector3.new(0, 1, 0) end
		f = f * (1 / f.Magnitude)
		local up = Vector3.new(0, 0, 1)
		local roll = math.atan2(up:Dot(b.right), up:Dot(b.up))
		local pitch = math.atan2(f:Dot(b.up), f:Dot(b.fwd))
		local yaw = math.atan2(f:Dot(b.right), f:Dot(b.fwd))
		return {1, 0,
			math.clamp(3.5 * pitch + 0.8 * b.angVel:Dot(b.right), -1, 1),
			math.clamp(3.5 * yaw - 0.8 * b.angVel:Dot(b.up), -1, 1),
			math.clamp(3 * roll + 0.6 * b.angVel:Dot(b.fwd), -1, 1), 0, 0, 0}
	end

	-- switches set by the menu (shared by Milka, Milka Beta and Student)
	local function on(name) return not Nexto.tuning or Nexto.tuning[name] ~= false end
	local holding = false -- true while defending or fetching boost

	local GRAV = Vector3.new(0, 0, -650)
	local function future(ball, t)
		local P = ball.pos + ball.vel * t + GRAV * (0.5 * t * t)
		return Vector3.new(P.X, P.Y, math.max(P.Z, 93)) -- bounces are not simulated
	end

	-- is the ball about to go into our goal?
	local function threat(ball, m)
		local vy = ball.vel.Y * m
		if vy > -500 then return false end
		local t = (-5120 - ball.pos.Y * m) / vy
		return t > 0 and t < 2.5 and math.abs(ball.pos.X + ball.vel.X * t) < 1100
	end

	-- full speed toward a point on the ground
	local function driveTo(car, target, useBoost)
		local b = car.body
		local d = target - b.pos
		local angle = math.atan2(d:Dot(b.right), d:Dot(b.fwd))
		local steer = math.clamp(3 * angle, -1, 1)
		local speed = b.vel.Magnitude
		local boost = (useBoost and math.abs(angle) < 0.3 and speed < 2250) and 1 or 0
		local slide = (math.abs(angle) > 1.9 and speed > 400) and 1 or 0
		return {1, steer, 0, steer, 0, 0, boost, slide}
	end

	local function defend(car, ball, m)
		if not threat(ball, m) then return nil end
		local p, bp = car.body.pos, ball.pos
		if (p.Y - bp.Y) * m > -100 then
			-- wrong side of the ball: fall back to the far post
			local side = bp.X >= 0 and -1 or 1
			return driveTo(car, Vector3.new(side * 700, -4700 * m, 17), true)
		end
		if (bp - p).Magnitude < 600 then return nil end -- close enough: Nexto takes it
		local speed = math.max(car.body.vel.Magnitude, (car.boost or 0) > 10 and 1600 or 1200)
		for i = 1, 25 do
			local P = future(ball, i * 0.1)
			if P.Z < 250 and Vector3.new(P.X - p.X, P.Y - p.Y, 0).Magnitude <= speed * i * 0.1 then
				-- hit it from the goal side and slightly inside, so it leaves toward the wall
				local side = P.X >= 0 and 1 or -1
				return driveTo(car, P + Vector3.new(-side * 90, -100 * m, 0), true)
			end
		end
		return driveTo(car, Vector3.new(math.clamp(bp.X, -800, 800), -4900 * m, 17), true)
	end

	-- low on boost and the ball is far: take a pad that is on the way
	local function fetchBoost(w, car, ball, m)
		if (car.boost or 0) >= 55 or ball.vel.Y * m < -500 then return nil end
		local p, bp = car.body.pos, ball.pos
		local function dist(a, c) return Vector3.new(a.X - c.X, a.Y - c.Y, 0).Magnitude end
		local direct = dist(p, bp)
		if direct < 1500 then return nil end
		local best, score = nil, math.huge
		for _, pad in w.pads and w.pads.pads or {} do
			local detour = dist(p, pad.pos) + dist(pad.pos, bp) - direct
			if pad.isActive and detour < (pad.isBig and 1800 or 700) and (pad.pos.Y - bp.Y) * m < 0 then
				local value = dist(p, pad.pos) - (pad.isBig and 1200 or 0)
				if value < score then best, score = pad.pos, value end
			end
		end
		return best and driveTo(car, best, false)
	end

	-- used by the lessons: never cut a takeoff, an aerial or a save
	function DeadCar.busy() return jumpAt ~= nil or flying or holding or commit ~= nil end
	function DeadCar.urgent(w, invert)
		return on("defense") and w.car.isOnGround and threat(w.ball.body, invert and -1 or 1)
	end

	function DeadCar.reset()
		holding = false
		calls, jumpAt, groundAct = 0, nil, nil
		flying, flew, commit = false, false, nil
		duty, wallJump, dropUntil = 0, false, 0
		groundPrev = {0, 0, 0, 0, 0, 0, 0, 0}
	end

	local function steerTo(car, target)
		local b = car.body
		local d = target - b.pos
		return math.clamp(3 * math.atan2(d:Dot(b.right), d:Dot(b.fwd)), -1, 1), math.atan2(d:Dot(b.right), d:Dot(b.fwd))
	end

	local function result(a, source)
		return {action = a, index = 1, confidence = 1, entities = 0, source = source}
	end

	-- ===== Milka Beta: trajectory prediction and committed aerials =====
	local commit = nil -- tick of the takeoff while we are going for the ball
	local duty, wallJump, dropUntil = 0, false, 0

	-- ball path with floor and wall bounces (approximate), one point every 0.1 s up to 2.5 s
	local function predict(ball)
		local p, v, path, h = ball.pos, ball.vel, {}, 1 / 60
		for i = 1, 150 do
			v += GRAV * h
			p += v * h
			local x, y, z, vx, vy, vz = p.X, p.Y, p.Z, v.X, v.Y, v.Z
			if z < 93 then z = 93 vz = math.abs(vz) * 0.6 end
			if math.abs(x) > 4003 then x = math.clamp(x, -4003, 4003) vx = -vx * 0.6 end
			if math.abs(y) > 5027 and math.abs(x) > 800 then y = math.clamp(y, -5027, 5027) vy = -vy * 0.6 end
			p, v = Vector3.new(x, y, z), Vector3.new(vx, vy, vz)
			if i % 6 == 0 then path[#path + 1] = {t = i * h, pos = p} end
		end
		return path
	end

	-- where to put the car: a bit under the ball and behind it
	local function hitPoint(P, m)
		local goal = Vector3.new(-P.X, 5120 * m - P.Y, 0)
		return P - goal * (45 / math.max(goal.Magnitude, 1)) - Vector3.new(0, 0, 75)
	end

	-- first point of the path we can reach in the air with the boost we have
	local function intercept(car, path, m)
		local b, boost = car.body, car.boost or 0
		for _, s in path do
			local P, t = s.pos, s.t
			if P.Z > 300 and P.Z < 1800 and math.abs(P.X) < 4050 and math.abs(P.Y) < 5050 then
				local flat = Vector3.new(P.X - b.pos.X, P.Y - b.pos.Y, 0).Magnitude
				if car.isOnGround and b.up.Z > 0.5 then
					local tmin = 0.3 + P.Z / 800
					local cost = 10 + 22 * t + P.Z / 45 -- far and high = more boost
					if t >= tmin and boost >= cost and flat <= math.max(b.vel.Magnitude, 1500) * t then
						return hitPoint(P, m), t, tmin
					end
				else
					local need = (hitPoint(P, m) - b.pos - b.vel * t) * (2 / (t * t)) - GRAV
					if t >= 0.2 and need.Magnitude < 1100 then return hitPoint(P, m), t, 0 end
				end
			end
		end
		return nil
	end

	-- point the nose where the acceleration is needed, and boost
	local function guide(car, target, T)
		local b = car.body
		local need = (target - b.pos - b.vel * T) * (2 / (T * T)) - GRAV
		local aimed = Vector3.new(need.X * 1.3, need.Y * 1.3, need.Z)
		local f = aimed * (1 / math.max(aimed.Magnitude, 1))
		local pitch = math.atan2(f:Dot(b.up), f:Dot(b.fwd))
		local yaw = math.atan2(f:Dot(b.right), math.abs(f:Dot(b.fwd))) -- behind: flip with pitch only
		local up = Vector3.new(0, 0, 1)
		local roll = math.abs(f.Z) < 0.8 and b.fwd:Dot(f) > 0.7 and math.atan2(up:Dot(b.right), up:Dot(b.up)) or 0
		local boosting = 0
		if b.fwd:Dot(f) > 0.7 then
			duty += math.clamp(need:Dot(b.fwd) / 991, 0, 1)
			if duty >= 1 then duty, boosting = duty - 1, 1 end
		end
		return {1, 0,
			math.clamp(3.5 * pitch + 0.8 * b.angVel:Dot(b.right), -1, 1),
			math.clamp(3.5 * yaw - 0.8 * b.angVel:Dot(b.up), -1, 1),
			math.clamp(3 * roll + 0.6 * b.angVel:Dot(b.fwd), -1, 1), 0, boosting, 0}
	end

	function DeadCar.decide(w, prev, invert, beta, pause)
		local car, ball = w.car, w.ball.body
		local b = car.body
		local m = invert and -1 or 1
		calls += 1
		holding = false
		local tick = w.tick or calls * 4
		local bp, p = ball.pos, b.pos
		local flat = Vector3.new(bp.X - p.X, bp.Y - p.Y, 0).Magnitude

		-- 1) takeoff sequence: hold jump, release, double jump
		if car.isOnGround and b.up.Z < -0.5 then
			jumpAt, commit, flying, holding = nil, nil, false, false
			dropUntil = tick + 180
			return result({0, 0, 0, 0, 0, tick % 16 < 8 and 1 or 0, 0, 0}, "recovery")
		end
		if tick < dropUntil and dropUntil - tick <= 180 then
			if not car.isOnGround then return result(recover(car), "recovery") end
			dropUntil = 0
		end

		if jumpAt then
			local t = tick - jumpAt
			flew = true
			if t < 0 or t > 34 or car.isDemoed or (bp - p).Magnitude > (DeadCar.pro and 4000 or 1600) then
				jumpAt = nil
			elseif wallJump and t >= 8 then
				jumpAt, wallJump, flew = nil, false, true
				return result(guide(car, hitPoint(future(ball, 0.5), m), 0.5), "takeoff")
			elseif t < 24 then
				local yaw = 0
				if commit and t > 8 then yaw = guide(car, hitPoint(future(ball, 0.6), m), 0.6)[4] end
				return result({1, 0, t > 8 and 1 or 0, yaw, 0, 1, 1, 0}, "takeoff")
			elseif t < 30 then
				return result({1, 0, 0, 0, 0, 0, 1, 0}, "takeoff")
			else
				jumpAt = nil
				return result({1, 0, 0, 0, 0, 1, 1, 0}, "takeoff")
			end
		end

		-- 2) airborne with the ball in the air: aerial pilot
		if commit and (car.isDemoed or tick < commit or tick - commit > 360 or (car.isOnGround and tick - commit > 40)) then
			commit = nil
		end
		if not car.isOnGround then
			flying = canFly(car, ball, m)
			-- far from the ball: fly to the predicted point, the aerial pilot takes over up close
			if commit and (car.boost or 0) > 0 then
				local target, T
				if (bp - p).Magnitude < 450 and bp.Z > 250 then
					T = 0.3
					target = hitPoint(bp + ball.vel * T + GRAV * (0.5 * T * T), m)
				else
					target, T = intercept(car, predict(ball), m)
				end
				if target then
					flew = true
					return result(guide(car, target, T), "attack")
				end
				commit = nil
			end
			if flying then
				flew = true
				return result(DeadCar.air(car, ball, m), "aerial")
			end
			-- aerial abandoned: straighten up instead of improvising
			if flew and p.Z > 60 then return result(recover(car), "recovery") end
		else
			flying, flew = false, false
			local onWall = b.up.Z < 0.5
			local steer, angle = steerTo(car, bp + ball.vel * 0.35)
			local boost = car.boost or 0

			-- Milka Beta: go for it, or wait for the ball, depending on height, distance and boost
			if DeadCar.pro and on("aerials") and not (on("defense") and threat(ball, m)) then
				local path = predict(ball)
				local target, T, tmin = intercept(car, path, m)
				local behind = (p.Y - bp.Y) * m < 250
				if onWall then
					local close = bp.Z > 250 and (bp - p).Magnitude < 1100
					if p.Z > 150 and boost >= 25 and behind and (target or close)
						and b.fwd:Dot((target or bp) - p) > 0.5 * ((target or bp) - p).Magnitude then
						jumpAt, commit, wallJump = tick, tick, true
						return result({1, 0, 0, 0, 0, 1, 1, 0}, "takeoff")
					end
				elseif target and behind then
					local s, a = steerTo(car, target)
					if T <= tmin + 0.6 and math.abs(a) < 0.15 then
						jumpAt, commit, wallJump = tick, tick, false
						return result({1, s, 0, 0, 0, 1, 1, 0}, "takeoff")
					end
					holding = true
					local drive = driveTo(car, target, true)
					groundAct, groundPrev = nil, drive
					return result(drive, "attack")
				elseif boost < 25 and bp.Z > 500 and flat > 800 then
					-- not enough boost: wait where the ball will come down
					for _, s in path do
						if s.pos.Z < 200 then
							local a = driveTo(car, s.pos - Vector3.new(0, 300 * m, 0), false)
							if Vector3.new(s.pos.X - p.X, s.pos.Y - p.Y, 0).Magnitude < 500 then a[1] = 0 end
							holding, groundAct, groundPrev = true, nil, a
							return result(a, "wait")
						end
					end
				end
			end

			-- 3) jump to the ball from the ground or the wall
			if on("aerials") and not onWall and boost > minBoost(30) and (p.Y - bp.Y) * m < 0 then
				local P = future(ball, 0.7)
				local d = Vector3.new(P.X - p.X, P.Y - p.Y, 0).Magnitude
				local s, a = steerTo(car, P)
				if P.Z > 300 and P.Z < 850 and d > 200 and d < 1000 and math.abs(a) < 0.3 and (bp - p).Magnitude < 1400 then
					jumpAt = tick
					return result({1, s, 0, 0, 0, 1, 1, 0}, "takeoff")
				end
			end
			if boost > minBoost(45) and bp.Z > 300 and math.abs(angle) < 0.25 and (p.Y - bp.Y) * m < 0 then
				local fromGround = not onWall and bp.Z < 850 and flat > 200 and flat < 950 and ball.vel.Z > -250
				local fromWall = onWall and p.Z > 250 and (bp - p).Magnitude < 900
				if fromGround or fromWall then
					jumpAt = tick
					return result({1, steer, 0, 0, 0, 1, 1, 0}, "takeoff")
				end
			end

			-- 4) on the wall: follow the ball
			if onWall and (bp - p).Magnitude < 1800 then
				return result({1, steer, 0, steer, 0, 0, boost > 20 and 1 or 0, 0}, "wall")
			end

			-- defense and boost pickup (ground only)
			if not onWall then
				local a, label = on("defense") and defend(car, ball, m), "defense"
				if not a and on("boost") then a, label = fetchBoost(w, car, ball, m), "boost" end
				if a then
					holding, groundAct, groundPrev = true, nil, a
					return result(a, label)
				end
			end

			-- 5) ball near a side wall: push it in to make it go up
			local side = bp.X >= 0 and 1 or -1
			if not onWall and boost > 30 and math.abs(bp.X) > 2900 and bp.Z < 300 and bp.Y * m < 3000
				and p.X * side < bp.X * side and p.Y * m < bp.Y * m and flat < 1500 then
				local s, a = steerTo(car, bp + Vector3.new(-side * 110, -60 * m, 0))
				if math.abs(a) < 1 then
					return result({1, s, 0, s, 0, 0, math.abs(a) < 0.3 and 1 or 0, 0}, "wall")
				end
			end
		end

		-- 6) otherwise Nexto, which decides every 8 ticks
		if not groundAct or calls % 2 == 1 or not car.isOnGround then
			local res = Nexto.decide(w, groundPrev, invert, beta, pause)
			groundAct, groundPrev = res.action, res.action
		end
		return result(groundAct, "Nexto")
	end

	-- safety net over everything above (Milka and Milka Beta)
	local decide = DeadCar.decide
	function DeadCar.decide(w, ...)
		local r = decide(w, ...)
		local car, ball = w.car, w.ball and w.ball.body
		if not (r and r.action and car and car.body and ball) then return r end
		local b, a = car.body, table.clone(r.action)
		if car.isOnGround then
			if b.up.Z >= -0.5 and b.up.Z < 0.5 then
				a[6], a[7] = 0, 0 -- on a wall: just drive, no jump, no boost
				jumpAt, commit = nil, nil
			elseif b.up.Z >= 0.5 and math.abs(a[2]) > 0.9 and b.vel.Magnitude > 900 then
				a[7] = 0 -- turning hard: no boost, so it does not circle around the target
			end
		elseif b.fwd:Dot(ball.pos - b.pos) < 0 then
			a[7] = 0 -- never boost away from the ball in the air
		end
		local out = table.clone(r)
		out.action = a
		return out
	end

	return DeadCar
end

end
MODULES['deadcar9'] = function(...)

-- DeadCar : Nexto au sol (Rolv-Arild, CC BY-NC-SA 4.0) + pilote aerien (air dribble, reset)
return function(Nexto)
	local DeadCar = {Name = "DeadCar", tickSkip = 4}
	local AIR_B64 = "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"
	local net

	local function b64decode(s)
		local map = {}
		local chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
		for i = 1, 64 do map[string.byte(chars, i)] = i - 1 end
		local out = buffer.create(#s // 4 * 3 + 3)
		local o = 0
		for i = 1, #s, 4 do
			local a, b, c, d = string.byte(s, i, i + 3)
			local x = map[a] * 262144 + map[b] * 4096 + (map[c] or 0) * 64 + (map[d] or 0)
			buffer.writeu8(out, o, x // 65536) o += 1
			if c ~= 61 then buffer.writeu8(out, o, (x // 256) % 256) o += 1 end
			if d ~= 61 then buffer.writeu8(out, o, x % 256) o += 1 end
		end
		return out
	end

	local function loadNet()
		if net then return end
		local buf, off = b64decode(AIR_B64), 0
		local function take(n)
			local t = table.create(n, 0)
			for i = 1, n do t[i] = buffer.readf32(buf, off) off += 4 end
			return t
		end
		net = {}
		for i, d in {{31, 128}, {128, 128}, {128, 13}} do
			net[i] = {nin = d[1], nout = d[2], w = take(d[1] * d[2]), b = take(d[2])}
		end
	end

	local function forward(x)
		for l = 1, 3 do
			local L = net[l]
			local y = table.create(L.nout, 0)
			for o = 1, L.nout do
				local s, base = L.b[o], (o - 1) * L.nin
				for i = 1, L.nin do s += L.w[base + i] * x[i] end
				y[o] = l < 3 and math.tanh(s) or s
			end
			x = y
		end
		return x
	end

	-- m = -1 pour l'equipe orange : le reseau attaque toujours vers +Y
	function DeadCar.observe(car, ball, m)
		local b = car.body
		local function V(v) return vector.create(v.X * m, v.Y * m, v.Z) end
		local p, v, w = V(b.pos), V(b.vel), V(b.angVel)
		local F, R, U = V(b.fwd), V(b.right), V(b.up)
		local bp, bv = V(ball.pos), V(ball.vel)
		local o = {}
		local function push3(a, b_, c) o[#o + 1] = a o[#o + 1] = b_ o[#o + 1] = c end
		local function loc(a, k) push3(vector.dot(F, a) / k, vector.dot(R, a) / k, vector.dot(U, a) / k) end
		loc(bp - p, 600) loc(bv - v, 1000) loc(v, 2300) loc(w, 5.5)
		push3(F.x, F.y, F.z) push3(R.x, R.y, R.z) push3(U.x, U.y, U.z)
		push3(p.x / 4096, p.y / 5120, p.z / 1000)
		loc(vector.create(0, 5250, 350) - bp, 6000)
		local noFlip = car.hasDoubleJumped or car.hasFlipped or (car.hasJumped and (car.airTimeSinceJump or 0) > 1.25)
		o[#o + 1] = (car.boost or 0) / 100
		o[#o + 1] = noFlip and 0 or 1
		o[#o + 1] = car.hasJumped and 1 or 0
		o[#o + 1] = car.isFlipping and 1 or 0
		return o
	end

	function DeadCar.air(car, ball, m)
		loadNet()
		local l = forward(DeadCar.observe(car, ball, m))
		local a, j = {}, 0
		for h, n in {3, 3, 3, 2, 2} do
			local best = 1
			for i = 2, n do if l[j + i] > l[j + best] then best = i end end
			a[h] = best - 1
			j += n
		end
		return {1, 0, a[1] - 1, a[2] - 1, a[3] - 1, a[5], a[4], 0}
	end

	local calls, jumpAt, groundAct, groundPrev = 0, nil, nil, {0, 0, 0, 0, 0, 0, 0, 0}
	local flying, flew = false, false

	-- le pilote aerien ne prend la main que dans les situations proches de son entrainement
	local function canFly(car, ball, m)
		local p, bp = car.body.pos, ball.pos
		local dist = (bp - p).Magnitude
		if bp.Z < 250 or p.Z < 40 or p.Z > 1800 or car.isDemoed then return false end
		if math.abs(p.X) > 3950 or math.abs(bp.X) > 3950 or math.abs(p.Y) > 5000 then return false end
		if (car.boost or 0) < (flying and 1 or 20) then return false end
		-- rester derriere la balle (cote de son propre but), sinon on abandonne
		if (p.Y - bp.Y) * m > (flying and 350 or 100) then return false end
		return dist < (flying and 1500 or 1100)
	end

	-- retombe proprement sur ses roues
	local function recover(car)
		local b = car.body
		local f = Vector3.new(b.vel.X, b.vel.Y, 0)
		if f.Magnitude < 300 then f = Vector3.new(b.fwd.X, b.fwd.Y, 0) end
		if f.Magnitude < 0.05 then f = Vector3.new(0, 1, 0) end
		f = f * (1 / f.Magnitude)
		local up = Vector3.new(0, 0, 1)
		local roll = math.atan2(up:Dot(b.right), up:Dot(b.up))
		local pitch = math.atan2(f:Dot(b.up), f:Dot(b.fwd))
		local yaw = math.atan2(f:Dot(b.right), f:Dot(b.fwd))
		return {1, 0,
			math.clamp(3.5 * pitch + 0.8 * b.angVel:Dot(b.right), -1, 1),
			math.clamp(3.5 * yaw - 0.8 * b.angVel:Dot(b.up), -1, 1),
			math.clamp(3 * roll + 0.6 * b.angVel:Dot(b.fwd), -1, 1), 0, 0, 0}
	end

	function DeadCar.reset()
		calls, jumpAt, groundAct = 0, nil, nil
		flying, flew = false, false
		groundPrev = {0, 0, 0, 0, 0, 0, 0, 0}
	end

	local function steerTo(car, target)
		local b = car.body
		local d = target - b.pos
		return math.clamp(3 * math.atan2(d:Dot(b.right), d:Dot(b.fwd)), -1, 1), math.atan2(d:Dot(b.right), d:Dot(b.fwd))
	end

	local function result(a, source)
		return {action = a, index = 1, confidence = 1, entities = 0, source = source}
	end

	function DeadCar.decide(w, prev, invert, beta, pause)
		local car, ball = w.car, w.ball.body
		local b = car.body
		local m = invert and -1 or 1
		calls += 1
		local tick = w.tick or calls * 4
		local bp, p = ball.pos, b.pos
		local flat = Vector3.new(bp.X - p.X, bp.Y - p.Y, 0).Magnitude

		-- 1) sequence de decollage : saut maintenu, relache, double saut
		if jumpAt then
			local t = tick - jumpAt
			flew = true
			if t < 0 or t > 34 or car.isDemoed or (bp - p).Magnitude > 1600 then
				jumpAt = nil
			elseif t < 24 then
				return result({1, 0, t > 8 and 1 or 0, 0, 0, 1, 1, 0}, "decollage")
			elseif t < 30 then
				return result({1, 0, 0, 0, 0, 0, 1, 0}, "decollage")
			else
				jumpAt = nil
				return result({1, 0, 0, 0, 0, 1, 1, 0}, "decollage")
			end
		end

		-- 2) en l'air avec la balle en l'air : pilote aerien
		if not car.isOnGround then
			flying = canFly(car, ball, m)
			if flying then
				flew = true
				return result(DeadCar.air(car, ball, m), "aerien")
			end
			-- aerienne abandonnee : on se remet droit au lieu d'improviser
			if flew and p.Z > 60 then return result(recover(car), "retour") end
		else
			flying, flew = false, false
			local onWall = b.up.Z < 0.5
			local steer, angle = steerTo(car, bp + ball.vel * 0.35)
			local boost = car.boost or 0

			-- 3) saut vers la balle depuis le sol ou le mur
			if boost > 45 and bp.Z > 300 and math.abs(angle) < 0.25 and (p.Y - bp.Y) * m < 0 then
				local fromGround = not onWall and bp.Z < 850 and flat > 200 and flat < 950 and ball.vel.Z > -250
				local fromWall = onWall and p.Z > 250 and (bp - p).Magnitude < 900
				if fromGround or fromWall then
					jumpAt = tick
					return result({1, steer, 0, 0, 0, 1, 1, 0}, "decollage")
				end
			end

			-- 4) sur le mur : suivre la balle
			if onWall and (bp - p).Magnitude < 1800 then
				return result({1, steer, 0, steer, 0, 0, boost > 20 and 1 or 0, 0}, "mur")
			end

			-- 5) balle pres d'un mur lateral : la pousser dedans pour la faire monter
			local side = bp.X >= 0 and 1 or -1
			if not onWall and boost > 30 and math.abs(bp.X) > 2900 and bp.Z < 300 and bp.Y * m < 3000
				and p.X * side < bp.X * side and p.Y * m < bp.Y * m and flat < 1500 then
				local s, a = steerTo(car, bp + Vector3.new(-side * 110, -60 * m, 0))
				if math.abs(a) < 1 then
					return result({1, s, 0, s, 0, 0, math.abs(a) < 0.3 and 1 or 0, 0}, "mur")
				end
			end
		end

		-- 6) sinon Nexto, qui decide tous les 8 ticks
		if not groundAct or calls % 2 == 1 or not car.isOnGround then
			local res = Nexto.decide(w, groundPrev, invert, beta, pause)
			groundAct, groundPrev = res.action, res.action
		end
		return result(groundAct, "Nexto")
	end

	return DeadCar
end

end
MODULES['assist'] = function(...)
local TICK = 1 / 120
local PATH_STRIDE = 4
local A = {path = {}, live = nil}

local function stateOf(car)
	local b = car.body
	return {
		pos = b.pos, vel = b.vel, angVel = b.angVel, rot = {forward = b.fwd, right = b.right, up = b.up},
		boost = car.boost, isOnGround = car.isOnGround, isFlipping = car.isFlipping,
		hasFlipped = car.hasFlipped, hasDoubleJumped = car.hasDoubleJumped, isDemoed = car.isDemoed,
	}
end

local UP = vector.create(0, 0, 1)
local function clamp1(x) return math.clamp(x, -1, 1) end
local function flat(v) return vector.create(v.x, v.y, 0) end
local function angleTo(rot, dir)
	return math.atan2(vector.dot(dir, rot.right), vector.dot(dir, rot.forward))
end

local function now() return (A.live and A.live.tick or 0) * TICK end

local function orient(c, st, f)
	local rot, w = st.rot, st.angVel
	local eRoll = math.atan2(vector.dot(UP, rot.right), vector.dot(UP, rot.up))
	local ePitch = math.atan2(vector.dot(f, rot.up), vector.dot(f, rot.forward))
	local eYaw = math.atan2(vector.dot(f, rot.right), vector.dot(f, rot.forward))
	c.roll = clamp1(3 * eRoll + 0.6 * vector.dot(w, rot.forward))
	c.pitch = clamp1(3.5 * ePitch + 0.8 * vector.dot(w, rot.right))
	c.yaw = clamp1(3.5 * eYaw - 0.8 * vector.dot(w, rot.up))
end
local function recover(c, st, heading)
	local h = heading or flat(st.rot.forward)
	if vector.magnitude(h) < 1 then h = vector.create(0, 1, 0) end
	orient(c, st, vector.normalize(h))
end

local dodge
local function startDodge(st, target)
	if dodge or not st.isOnGround then return end
	local a = angleTo(st.rot, flat(target - st.pos))
	local p, y = -math.cos(a), math.sin(a)
	local m = math.max(math.abs(p), math.abs(y))
	dodge = { t0 = now(), pitch = p / m, yaw = y / m }
end
local function runDodge(c)
	if not dodge then return false end
	local dt = now() - dodge.t0
	if dt > 0.9 or dt < 0 then dodge = nil return false end
	c.pitch, c.yaw, c.roll = 0, 0, 0
	if dt < 0.08 then
		c.jump = true
	elseif dt < 0.13 then
		c.jump = false
	elseif dt < 0.2 then
		c.jump, c.pitch, c.yaw = true, dodge.pitch, dodge.yaw
	else
		c.jump, c.pitch, c.yaw = false, dodge.pitch, dodge.yaw
	end
	return true
end

local function nearBall(st, within)
	local b = A.path[math.max(1, math.floor(0.15 / (PATH_STRIDE * TICK)))]
	if not b or st.rot.up.z < 0.7 then return nil end
	local d = b.pos - (st.pos + st.vel * 0.15)
	if b.pos.z > 220 or math.abs(d.z) > 200 then return nil end
	local fwd, side = vector.dot(d, st.rot.forward), vector.dot(d, st.rot.right)
	if vector.magnitude(flat(d)) < within and fwd > -40 and math.abs(side) < 130 then return b.pos end
end

function A.drive(c, live, opts)
	local me = live.me
	if not me then return end
	A.live = live
	local st = stateOf(me.car)
	if opts.autoFlip and st.isOnGround and not dodge then
		local b = nearBall(st, opts.flipRange)
		if b then startDodge(st, b) end
	end
	local idleAir = math.abs(c.pitch) + math.abs(c.yaw) + math.abs(c.roll) < 0.1
	if opts.autoRecover and idleAir and not st.isOnGround and not st.isFlipping and not dodge then
		local v = flat(st.vel)
		recover(c, st, vector.magnitude(v) > 300 and v or nil)
	end
	runDodge(c)
end

function A.reset() dodge = nil end

return A

end
MODULES['ssl'] = function(...)

-- SSL = Nexto, plus three scripted mechanics taken over only when their conditions are met.
-- Trigger conditions and input order come from rocket-league-ssl-bot (SSLMechanics.py, ssl_game_controller.py).
return function(Nexto)
	local SSL = {Name = "SSL", tickSkip = 8, flick = true, flipReset = true, dribble = true}

	local TICK = 1 / 120
	local GRAVITY = Vector3.new(0, 0, -650)
	local UP = Vector3.new(0, 0, 1)
	local mode, t0, cooldownUntil, resetAt, flipAt, flipDir = nil, 0, 0, nil, nil, nil

	local function stop(tick, wait)
		mode, resetAt, flipAt, flipDir = nil, nil, nil, nil
		SSL.tickSkip = 8
		cooldownUntil = tick + (wait or 60)
	end

	local function start(name, tick)
		mode, t0, resetAt, flipAt, flipDir = name, tick, nil, nil, nil
		SSL.tickSkip = 2
	end

	function SSL.reset()
		stop(0, 0)
		cooldownUntil = 0
	end

	local function flat(v) return Vector3.new(v.X, v.Y, 0) end
	local function unit(v, fallback) return v.Magnitude > 1e-3 and v.Unit or fallback end
	local function axis(x) return math.clamp(x, -1, 1) end
	local function hasFlip(car) return not (car.hasFlipped or car.hasDoubleJumped) end

	-- point the nose along `f` and the roof along `u`
	local function aim(b, f, u)
		local w = b.angVel
		local pitch = 3.5 * math.atan2(f:Dot(b.up), f:Dot(b.fwd)) + 0.8 * w:Dot(b.right)
		local yaw = 3.5 * math.atan2(f:Dot(b.right), f:Dot(b.fwd)) - 0.8 * w:Dot(b.up)
		local roll = 3 * math.atan2(u:Dot(b.right), u:Dot(b.up)) + 0.6 * w:Dot(b.fwd)
		return axis(pitch), axis(yaw), axis(roll)
	end

	-- pitch / yaw of a dodge toward a world direction
	local function dodgeInput(b, dir)
		local a = math.atan2(dir:Dot(b.right), dir:Dot(b.fwd))
		local p, y = -math.cos(a), math.sin(a)
		local m = math.max(math.abs(p), math.abs(y))
		return p / m, y / m
	end

	-- acceleration needed to be at `offset` from the ball in `T` seconds
	local function chase(b, ball, offset, T)
		local future = ball.pos + ball.vel * T + GRAVITY * (0.5 * T * T)
		return (future + offset - b.pos - b.vel * T) * (2 / (T * T)) - GRAVITY
	end

	-- AIR DRIBBLE: jump, then boost under and behind the ball
	local function dribble(w, tick, shot)
		local car = w.car
		local b, ball = car.body, w.ball.body
		local t = (tick - t0) * TICK
		local dist = (ball.pos - b.pos).Magnitude
		if (car.boost or 0) <= 0 or dist > 700 or ball.pos.Z < 180 or t > 4 or (t > 0.5 and car.isOnGround) then
			return nil
		end

		if SSL.flipReset and b.pos.Z > 500 and dist < 250 and (car.boost or 0) > 15 then
			start("reset", tick)
			return {0, 0, 0, 0, 0, 0, 0, 0}
		end

		local need = chase(b, ball, -shot * 95 - UP * 75, 0.45)
		local nose = unit(need, UP)
		local pitch, yaw, roll = aim(b, nose, UP)
		local boost = (b.fwd:Dot(nose) > 0.75 and need.Magnitude > 450) and 1 or 0
		return {1, yaw, pitch, yaw, roll, t < 0.2 and 1 or 0, boost, 0}
	end

	-- FLIP RESET: wheels toward the ball, touch it, then flip toward the goal
	local function flipReset(w, tick, shot)
		local car = w.car
		local b, ball = car.body, w.ball.body
		local t = (tick - t0) * TICK
		local toBall = ball.pos - b.pos
		local dist = toBall.Magnitude

		if flipAt then
			local dt = (tick - flipAt) * TICK
			if dt > 0.6 then return nil end
			return {1, 0, flipDir[1], flipDir[2], 0, dt < 0.1 and 1 or 0, 0, 0}
		end

		-- wheels on something while high up next to the ball = the reset
		if not resetAt and car.isOnGround and b.pos.Z > 300 and dist < 200 then resetAt = tick end

		if resetAt and hasFlip(car) and (tick - resetAt) * TICK > 0.1 and dist < 280 then
			flipAt = tick
			flipDir = {dodgeInput(b, unit(flat(toBall), shot))}
			return {1, 0, flipDir[1], flipDir[2], 0, 1, 0, 0}
		end

		if t > 2.5 or dist > 600 or b.pos.Z < 250 then return nil end

		local roof = unit(toBall, UP)
		local f = unit(shot - roof * shot:Dot(roof), b.fwd)
		local pitch, yaw, roll = aim(b, f, roof)
		local need = chase(b, ball, -roof * 40, 0.35)
		local boost = (not resetAt and b.fwd:Dot(unit(need, UP)) > 0.6 and need.Magnitude > 500) and 1 or 0
		return {1, yaw, pitch, yaw, roll, 0, boost, 0}
	end

	-- FLICK (musty): jump, nose down, backflip into the ball
	local function flick(tick)
		local t = (tick - t0) * TICK
		if t < 0.1 then return {1, 0, 0, 0, 0, 1, 0, 0} end
		if t < 0.35 then return {1, 0, -1, 0, 0, 0, 0, 0} end
		if t < 0.45 then return {1, 0, 1, 0, 0, 1, 0, 0} end
		if t < 0.9 then return {1, 0, 1, 0, 0, 0, 0, 0} end
		return nil
	end

	local function detect(w, tick, shot, goal)
		local car = w.car
		local b, ball = car.body, w.ball.body
		if tick < cooldownUntil or car.isDemoed then return end

		local d = ball.pos - b.pos
		local flatDist = flat(d).Magnitude
		local facing = flat(b.fwd):Dot(shot)
		local boost = car.boost or 0

		if car.isOnGround then
			if b.up.Z < 0.9 then return end
			local carried = ball.pos.Z > 110 and ball.pos.Z < 230 and flatDist < 150
				and (ball.vel - b.vel).Magnitude < 350
			if SSL.flick and carried and facing > 0.7 and hasFlip(car) then
				local pressed = (flat(goal - b.pos)).Magnitude < 3500
				for _, c in w.opponents or {} do
					if (c.body.pos - b.pos).Magnitude < 1100 then pressed = true end
				end
				if pressed then start("flick", tick) end
				return
			end
			if SSL.dribble and boost >= 50 and ball.pos.Z > 300 and ball.pos.Z < 900 and ball.vel.Z > -250
				and flatDist > 150 and flatDist < 600 and facing > 0.8 and flat(d):Dot(shot) > 0
				and flat(b.fwd):Dot(unit(flat(d), shot)) > 0.85 then
				start("dribble", tick)
			end
		elseif b.pos.Z > 200 and ball.pos.Z > 300 and d.Magnitude < 300 and boost > 20 and flat(d):Dot(shot) > 0 then
			if SSL.flipReset and b.pos.Z > 500 and d.Magnitude < 250 then
				start("reset", tick)
			elseif SSL.dribble then
				start("dribble", tick)
			end
		end
	end

	local LABEL = {dribble = "Air dribble", reset = "Flip reset", flick = "Flick"}

	function SSL.decide(w, prev, invert, beta, pause)
		local tick = w.tick or 0
		if tick < t0 then SSL.reset() t0 = 0 end
		local goal = Vector3.new(0, invert and -5120 or 5120, 320)
		local shot = unit(flat(goal - w.ball.body.pos), Vector3.new(0, invert and -1 or 1, 0))

		if not mode then detect(w, tick, shot, goal) end

		if mode then
			local name = mode
			local action
			if w.car.isDemoed then action = nil
			elseif name == "dribble" then action = dribble(w, tick, shot)
			elseif name == "reset" then action = flipReset(w, tick, shot)
			else action = flick(tick) end
			if action then
				local index = 1
				for i, a in Nexto.Actions do
					if a[1] == action[1] and a[6] == action[6] and a[7] == action[7] then index = i break end
				end
				return {action = action, index = index, confidence = 1, names = nil, attn = nil,
					entities = 0, source = LABEL[mode]}
			end
			stop(tick)
		end

		local res = Nexto.decide(w, prev, invert, beta, pause)
		res.source = "Nexto"
		return res
	end

	return SSL
end

end
MODULES['common'] = function(...)

-- tools shared by Mirror, Student and the recorder
local C = {}

function C.opponents(w)
	local out = {}
	if w.isMatch then
		local m = w.match
		local me = m.cars[w.index]
		if not me then return out end
		for i, e in m.cars do
			if i ~= w.index and e.car and not e.vacant and e.team ~= me.team then table.insert(out, {id = i, car = e.car}) end
		end
	else
		for i, c in w.opponents or {} do table.insert(out, {id = i, car = c}) end
	end
	return out
end

return C

end
MODULES['mirror'] = function(...)

-- Mirror: reflection of the opponent's car across the halfway line (y -> -y).
-- It drives with the game's controls: it follows the reflection, it does not teleport the car.
return function(Common)
	local Mirror = {Name = "Mirror", tickSkip = 2}
	local ZERO = {0, 0, 0, 0, 0, 0, 0, 0}
	local targetId, was, queue, jumpedLast

	function Mirror.reset()
		targetId, was, queue, jumpedLast = nil, nil, {}, false
	end
	Mirror.reset()

	local function reflect(v) return Vector3.new(v.X, -v.Y, v.Z) end
	local function axis(x) return math.clamp(x, -1, 1) end

	local function result(a, source)
		jumpedLast = a[6] > 0
		return {action = a, index = 1, confidence = 1, entities = 0, source = source}
	end

	local function pick(w)
		local list = Common.opponents(w)
		for _, o in list do if o.id == targetId then return o.car end end
		local best, bd = nil, math.huge
		for _, o in list do
			local d = (o.car.body.pos - w.ball.body.pos).Magnitude
			if d < bd then best, bd = o, d end
		end
		targetId, was = best and best.id, nil
		return best and best.car
	end

	-- nose towards f, roof towards u
	local function aim(b, f, u)
		local av = b.angVel
		local pitch = 3.5 * math.atan2(f:Dot(b.up), f:Dot(b.fwd)) + 0.8 * av:Dot(b.right)
		local yaw = 3.5 * math.atan2(f:Dot(b.right), f:Dot(b.fwd)) - 0.8 * av:Dot(b.up)
		local roll = 3 * math.atan2(u:Dot(b.right), u:Dot(b.up)) + 0.6 * av:Dot(b.fwd)
		return axis(pitch), axis(yaw), axis(roll)
	end

	function Mirror.decide(w, prev, invert)
		local car = w.car
		local b = car.body
		local opp = pick(w)
		if not opp or opp.isDemoed then
			was, queue = nil, {}
			return result(ZERO, "Mirror: no opponent")
		end
		local ob = opp.body
		local tPos, tVel = reflect(ob.pos), reflect(ob.vel)
		local tFwd, tUp = reflect(ob.fwd), reflect(ob.up)
		local ctl = opp.controls
		local boosting = opp.isBoosting or (ctl and ctl.boost) or false

		-- copy the opponent's jumps and flips
		if was then
			if was.ground and not opp.isOnGround and ob.vel.Z > 150 then
				queue = {"jump", "jump", "jump", "jump"}
			elseif opp.hasFlipped and not was.flipped then
				local dv = reflect(ob.vel - was.vel)
				dv = Vector3.new(dv.X, dv.Y, 0)
				if dv.Magnitude < 100 then dv = Vector3.new(tFwd.X, tFwd.Y, 0) end
				local a = math.atan2(dv:Dot(b.right), dv:Dot(b.fwd))
				local p, y = -math.cos(a), math.sin(a)
				local m = math.max(math.abs(p), math.abs(y), 1e-3)
				queue = {"release", {p / m, y / m}}
			elseif opp.hasDoubleJumped and not was.double then
				queue = {"release", {0, 0}}
			end
		end
		was = {ground = opp.isOnGround, flipped = opp.hasFlipped, double = opp.hasDoubleJumped, vel = ob.vel}

		local err = tPos + tVel * 0.1 - b.pos

		local step = table.remove(queue, 1)
		if step == "jump" then
			return result({1, 0, 0, 0, 0, 1, boosting and 1 or 0, 0}, "Mirror: jump")
		elseif step == "release" then
			return result({1, 0, 0, 0, 0, 0, boosting and 1 or 0, 0}, "Mirror: jump")
		elseif step then
			if jumpedLast then
				table.insert(queue, 1, step)
				return result(ZERO, "Mirror: jump")
			end
			return result({1, 0, step[1], step[2], 0, 1, boosting and 1 or 0, 0}, "Mirror: flip")
		end

		if not car.isOnGround then
			local pitch, yaw, roll = aim(b, tFwd, tUp)
			local need = tVel + err * 2 - b.vel
			local boost = b.fwd:Dot(tFwd) > 0.7 and (boosting or need:Dot(b.fwd) > 400)
			return result({1, yaw, pitch, yaw, roll, 0, boost and 1 or 0, 0}, "Mirror: air")
		end

		-- on the ground: wanted speed = reflection speed + position correction
		local want = tVel + err * 1.5
		want = want - b.up * want:Dot(b.up)
		local speed = b.vel:Dot(b.fwd)

		if want.Magnitude < 120 then
			return result({axis(-speed / 300), 0, 0, 0, 0, 0, 0, 0}, "Mirror: stop")
		end

		local along, side = want:Dot(b.fwd), want:Dot(b.right)
		local reverse = tVel:Dot(tFwd) < -100 or (along < 0 and err.Magnitude < 500)
		local angle = math.atan2(side, reverse and -along or along)
		local steer = axis(angle * 2.5)
		local goalSpeed = math.min(want.Magnitude, 2300) * (reverse and -1 or 1)
		if math.abs(angle) > 1.2 then goalSpeed = math.clamp(goalSpeed, -900, 900) end
		local diff = goalSpeed - speed
		local throttle = axis(diff / 200)
		local boost = not reverse and math.abs(angle) < 0.35 and speed < 2250
			and (diff > 300 and goalSpeed > 1300 or boosting and diff > 0)
		local slide = (math.abs(angle) > 1.9 and math.abs(speed) > 500) or (ctl and ctl.handbrake) or false
		return result({throttle, steer, 0, steer, 0, 0, boost and 1 or 0, slide and 1 or 0}, "Mirror")
	end

	return Mirror
end

end
MODULES['lessons'] = function(...)

-- Trainer mode lessons: {situation, controls} clips approved by the player.
local Http = game:GetService("HttpService")
local DIR = "Nightline/lessons"
local STEP = 4

local L = {clips = {}, buffer = {}, seconds = 3, lastTick = nil, saved = {}}

-- situation described in the car's frame: valid for both teams
function L.features(w, invert)
	local car = w.car
	local b, ball = car.body, w.ball.body
	local function loc(v, k) return v:Dot(b.fwd) / k, v:Dot(b.right) / k, v:Dot(b.up) / k end
	local f = {}
	local function push(...) for _, x in {...} do table.insert(f, x) end end
	push(loc(ball.pos - b.pos, 600))
	push(loc(ball.vel - b.vel, 1500))
	push(loc(b.vel, 2000))
	push(b.pos.Z / 500, ball.pos.Z / 500, b.up.Z)
	local goal = Vector3.new(0, invert and -5120 or 5120, b.pos.Z) - b.pos
	goal = goal.Magnitude > 1 and goal.Unit or b.fwd
	push(goal:Dot(b.fwd) * 0.5, goal:Dot(b.right) * 0.5)
	push((car.boost or 0) / 400, (car.hasFlipped or car.hasDoubleJumped) and 0 or 0.25)
	push(car.isOnGround and 1 or 0)
	return f
end

-- ball position and goal direction matter most, boost and flip less
local WEIGHT = {1.6, 1.6, 1.6, 0.7, 0.7, 0.7, 1, 1, 1, 1, 1, 1, 1.4, 1.4, 0.5, 0.5}

-- distance between two situations; ground and air are never mixed up
function L.distance(a, b, limit)
	if a[#a] ~= b[#b] then return math.huge end
	local s, max = 0, limit and limit * limit or math.huge
	for i = 1, #a - 1 do
		local d = (a[i] - b[i]) * (WEIGHT[i] or 1)
		s += d * d
		if s > max then return math.huge end
	end
	return math.sqrt(s)
end

-- every clip plus its left/right mirror: twice the situations from the same recordings
local mirrored = setmetatable({}, {__mode = "k"})
local function mirror(frames)
	local out = table.create(#frames)
	for i, fr in frames do
		local f, a = table.clone(fr.f), table.clone(fr.a)
		for _, k in {2, 5, 8, 14} do f[k] = -f[k] end -- right-hand components
		for _, k in {2, 4, 5} do a[k] = -a[k] end -- steer, yaw, roll
		out[i] = {f = f, a = a}
	end
	return out
end

function L.expand(clips)
	local out = {}
	for _, frames in clips do
		mirrored[frames] = mirrored[frames] or mirror(frames)
		table.insert(out, frames)
		table.insert(out, mirrored[frames])
	end
	return out
end

-- same clip saved in the folder and built into the script: search it once
local keys = setmetatable({}, {__mode = "k"})
local function key(frames)
	if keys[frames] then return keys[frames] end
	local t = {#frames}
	for _, v in frames[1] and frames[1].f or {} do table.insert(t, ("%.2f"):format(v)) end
	keys[frames] = table.concat(t, ",")
	return keys[frames]
end

function L.all()
	local clips, seen = table.clone(L.builtin or {}), {}
	for _, frames in clips do seen[key(frames)] = true end
	for _, frames in L.clips do
		if not seen[key(frames)] then table.insert(clips, frames) end
	end
	return L.expand(clips)
end

-- called every tick with the controls actually applied to your car
function L.capture(c, w, invert)
	local tick = w.tick
	if not tick then return end
	if L.lastTick then
		if tick < L.lastTick then table.clear(L.buffer) L.lastTick = nil
		elseif tick - L.lastTick < STEP then return end
	end
	if w.car.isDemoed then table.clear(L.buffer) return end
	L.lastTick = tick
	local a = {c.throttle or 0, c.steer or 0, c.pitch or 0, c.yaw or 0, c.roll or 0,
		c.jump and 1 or 0, c.boost and 1 or 0, c.handbrake and 1 or 0}
	table.insert(L.buffer, {f = L.features(w, invert), a = a})
	while #L.buffer > 8 * 120 / STEP do table.remove(L.buffer, 1) end
end

function L.save(botName)
	local n = math.min(#L.buffer, math.floor(L.seconds * 120 / STEP))
	if n < 5 then return false, "Nothing to record: play or let the bot drive for a few seconds" end
	local frames = table.create(n)
	for i = #L.buffer - n + 1, #L.buffer do table.insert(frames, L.buffer[i]) end
	local file = ("%s/lesson_%d_%d.json"):format(DIR, os.time(), math.floor(os.clock() * 1000) % 100000)
	local ok, err = pcall(writefile, file, Http:JSONEncode({format = 1, step = STEP, bot = botName, frames = frames}))
	if not ok then return false, "Could not write: " .. tostring(err) end
	table.insert(L.clips, frames)
	table.insert(L.saved, {file = file, frames = frames, bot = botName})
	return true, file
end

function L.undo()
	local last = table.remove(L.saved)
	if not last then return false end
	local i = table.find(L.clips, last.frames)
	if i then table.remove(L.clips, i) end
	pcall(delfile, last.file)
	return true
end

function L.remove(index)
	local item = table.remove(L.saved, index)
	if not item then return false end
	local i = table.find(L.clips, item.frames)
	if i then table.remove(L.clips, i) end
	pcall(delfile, item.file)
	return true
end

function L.load()
	if not isfolder(DIR) then makefolder(DIR) end
	table.clear(L.clips)
	table.clear(L.saved)
	if not listfiles then return 0 end
	local files = listfiles(DIR)
	table.sort(files)
	for _, file in files do
		local ok, data = pcall(function() return Http:JSONDecode(readfile(file)) end)
		if ok and type(data) == "table" and type(data.frames) == "table" then
			table.insert(L.clips, data.frames)
			table.insert(L.saved, {file = file, frames = data.frames, bot = data.bot})
		end
	end
	return #L.clips
end

return L

end
MODULES['builtin'] = function(...)
-- 21 lessons saved in Trainer mode (85 s): 17 situation values + 8 controls per frame
local DATA = [[
1.51 0.212 0.162 -.842 0.366 0.147 1.009 -.018 0.017 0.034 0.198 1 0.142 -.479 0.129 0.25 1 1 0.449 0 0.449 0 0 1 0;1.445 0.203 0.174 -.854 0.357 0.132 1.024 -.023 0.017 0.034 0.213 1 0.126 -.484 0.126 0.25 1 1 0.465 0 0.465 0 0 1 0;1.379 0.191 0.184 -.866 0.347 0.118 1.04 -.026 0.017 0.034 0.227 1 0.108 -.488 0.123 0.25 1 1 0.48 0 0.48 0 0 1 0;1.311 0.179 0.193 -.878 0.335 0.103 1.055 -.029 0.018 0.034 0.239 1 0.09 -.492 0.12 0.25 1 1 0.496 0 0.496 0 0 1 0;1.243 0.166 0.201 -.889 0.322 0.088 1.07 -.032 0.018 0.034 0.25 1 0.071 -.495 0.249 0.25 1 1 0.504 0 0.504 0 0 1 0;1.173 0.152 0.208 -.901 0.307 0.073 1.085 -.035 0.018 0.034 0.26 1 0.051 -.497 0.247 0.25 1 1 0.52 0 0.52 0 0 1 0;1.102 0.138 0.213 -.913 0.292 0.059 1.1 -.037 0.018 0.034 0.267 1 0.031 -.499 0.244 0.25 1 1 0.535 0 0.535 0 0 1 0;1.03 0.124 0.217 -.925 0.275 0.044 1.115 -.039 0.019 0.034 0.274 1 0.01 -.5 0.241 0.25 1 1 0.559 0 0.559 0 0 1 0;0.956 0.11 0.22 -.937 0.257 0.029 1.13 -.041 0.019 0.034 0.279 1 -.012 -.5 0.238 0.25 1 1 0.583 0 0.583 0 0 1 0;0.881 0.096 0.222 -.95 0.239 0.015 1.144 -.044 0.019 0.034 0.283 1 -.034 -.499 0.235 0.25 1 1 0.614 0 0.614 0 0 1 0;0.805 0.082 0.222 -.949 0.219 0 1.149 -.046 0.019 0.034 0.285 1 -.058 -.497 0.233 0.25 1 1 0.661 0 0.661 0 0 1 0;0.729 0.067 0.222 -.944 0.198 -.014 1.149 -.048 0.019 0.034 0.285 1 -.082 -.493 0.23 0.25 1 1 0.724 0 0.724 0 0 1 0;0.653 0.052 0.22 -.939 0.176 -.029 1.149 -.051 0.019 0.034 0.285 1 -.107 -.488 0.227 0.25 1 1 0.795 0 0.795 0 0 1 0;0.576 0.036 0.217 -.934 0.153 -.043 1.149 -.054 0.019 0.034 0.283 1 -.133 -.482 0.224 0.25 1 1 0.89 0 0.89 0 0 1 0;0.5 0.02 0.212 -.931 0.128 -.057 1.148 -.058 0.019 0.034 0.279 1 -.161 -.473 0.222 0.25 1 1 1 0 1 0 0 0 0;0.423 0.002 0.207 -.923 0.101 -.072 1.144 -.064 0.019 0.034 0.274 1 -.191 -.462 0.222 0.25 1 1 0 0 0 1 0 1 0;0.312 -.016 0.233 -1.425 -.058 0.405 1.148 -.068 0.019 0.034 0.308 1 -.214 -.452 0.219 0.25 1 1 1 0 1 0 0 0 0;0.208 -.025 0.252 -1.401 -.052 0.391 1.144 -.065 0.018 0.038 0.35 0.998 -.236 -.44 0.216 0.25 1 1 0 0 0 1 0 1 0;0.165 -.012 0.235 -1.214 -.004 0.438 1.079 -.08 -.056 0.064 0.39 0.94 -.235 -.421 0.213 0.25 1 1 0 0 0 1 0 1 0;0.137 -.001 0.224 -1.039 -.019 0.411 1.01 -.057 -.098 0.12 0.429 0.805 -.194 -.404 0.21 0.25 1 1 0 0 0 1 0 1 0;0.112 -.003 0.214 -.911 -.046 0.244 0.951 -.038 -.043 0.203 0.467 0.636 -.132 -.401 0.21 0.25 1 1 -1 0 -1 0 0 0 1;0.117 0.005 0.225 -.443 -.122 0.753 0.861 -.04 -.056 0.298 0.534 0.406 -.054 -.38 0.209 0.25 1 1 -.685 0 -.685 0 0 1 0;0.133 0.001 0.251 -.318 -.122 0.564 0.85 -.025 -.031 0.403 0.619 0.215 0.017 -.373 0.206 0.25 1 1 -.685 0 -.685 0 0 1 0;0.154 -.004 0.265 -.253 -.12 0.431 0.851 -.009 -.043 0.511 0.703 0.048 0.085 -.369 0.203 0.25 1 1 -.386 0 0 0 1 1 0;0.172 0.002 0.26 -.236 -.101 0.252 0.865 0.003 -.006 0.621 0.785 -.107 0.144 -.352 0.201 0.25 1 1 0 0 0 0 1 1 0;0.184 -.004 0.258 -.228 -.101 0.244 0.866 0.012 -.083 0.731 0.866 -.219 0.189 -.351 0.198 0.25 1 1 0 0 0 0 1 1 0;0.201 -.007 0.255 -.198 -.086 0.255 0.842 0.018 -.17 0.831 0.945 -.316 0.233 -.351 0.197 0.25 0 1 0 0 0 0 1 1 0;0.218 -.011 0.251 -.173 -.075 0.26 0.812 0.022 -.246 0.931 1.023 -.402 0.269 -.35 0.196 0.25 0 1 0 1 0 0 1 1 0;0.227 -.024 0.251 -.161 -.075 0.263 0.786 0.021 -.308 1.035 1.099 -.469 0.29 -.355 0.193 0.25 0 1 0 1 0 0 1 1 0;0.233 -.04 0.255 -.152 -.081 0.26 0.761 0.027 -.351 1.137 1.174 -.513 0.304 -.362 0.19 0.25 0 1 0 1 0 0 1 1 0;0.239 -.057 0.257 -.157 -.091 0.269 0.742 0.036 -.401 1.24 1.247 -.552 0.314 -.368 0.187 0.25 0 1 0 0 0 0 0 1 0;0.245 -.073 0.26 -.161 -.1 0.279 0.72 0.044 -.449 1.343 1.318 -.591 0.322 -.371 0.185 0.25 0 1 0 0 0 0 0 1 0;0.249 -.089 0.252 -.175 -.103 0.093 0.706 0.049 -.344 1.437 1.389 -.624 0.327 -.374 0.182 0 0 1 0 0 0 0 1 1 0;0.249 -.105 0.242 -.182 -.107 0.102 0.686 0.056 -.378 1.528 1.457 -.647 0.33 -.374 0.181 0 0 1 0 -.606 -1 1 0 0 0;0.247 -.126 0.23 -.178 -.115 0.104 0.66 0.083 -.401 1.617 1.524 -.644 0.335 -.371 0.181 0 0 1 0 -.78 -1 1 0 0 0;0.244 -.153 0.216 -.174 -.129 0.1 0.637 0.129 -.41 1.706 1.59 -.612 0.341 -.361 0.181 0 0 1 0 -.78 -1 1 0 0 0;0.241 -.181 0.197 -.169 -.145 0.089 0.617 0.191 -.402 1.793 1.654 -.549 0.349 -.339 0.181 0 0 1 0 -1 -1 1 0 0 0;0.238 -.21 0.173 -.163 -.163 0.071 0.597 0.261 -.375 1.878 1.717 -.457 0.36 -.305 0.181 0 0 1 0 1 -1 -1 1 0 0;0.24 -.227 0.153 -.155 -.178 0.06 0.57 0.316 -.359 1.963 1.778 -.394 0.37 -.27 0.181 0 0 1 0 1 -1 -1 1 0 0;0.247 -.235 0.136 -.144 -.19 0.056 0.533 0.359 -.358 2.046 1.837 -.363 0.377 -.236 0.181 0 0 1 0 1 -1 0 1 0 0;0.259 -.239 0.117 -.129 -.203 0.055 0.484 0.402 -.364 2.127 1.895 -.338 0.38 -.198 0.181 0 0 1 0 1 -1 0 1 0 0;0.276 -.238 0.095 -.11 -.215 0.056 0.424 0.443 -.375 2.207 1.952 -.316 0.376 -.157 0.181 0 0 1 0 -1 -1 0 1 0 0;0.294 -.233 0.074 -.088 -.226 0.055 0.358 0.481 -.381 2.286 2.007 -.292 0.369 -.113 0.181 0 0 1 0 -1 -1 0 1 0 0;0.314 -.223 0.057 -.064 -.236 0.053 0.29 0.514 -.38 2.363 2.06 -.265 0.362 -.067 0.181 0 0 1 0 -1 -1 0 1 0 0;0.336 -.208 0.045 -.048 -.244 0.05 0.229 0.542 -.374 2.439 2.112 -.238 0.355 -.018 0.179 0 0 1 0 -1 -1 0 1 1 0;0.357 -.187 0.038 -.04 -.251 0.046 0.174 0.563 -.365 2.512 2.163 -.215 0.346 0.031 0.176 0 0 1 0 -1 -1 0 1 1 0;0.377 -.161 0.036 -.03 -.257 0.043 0.117 0.579 -.355 2.584 2.212 -.197 0.336 0.082 0.174 0 0 1 0 -1 -1 0 1 1 0;0.395 -.128 0.04 -.017 -.262 0.039 0.059 0.588 -.344 2.653 2.26 -.188 0.323 0.134 0.171 0 0 1 0 -1 -1 0 1 1 0;0.41 -.089 0.05 -.001 -.265 0.034 0 0.591 -.329 2.72 2.306 -.185 0.305 0.189 0.168 0 0 1 0 -1 -1 1 1 1 0;0.419 -.047 0.063 0.018 -.267 0.02 -.06 0.596 -.296 2.783 2.35 -.173 0.281 0.255 0.165 0 0 1 0 -1 -1 1 1 1 0;0.422 -.006 0.081 0.038 -.264 0 -.119 0.598 -.249 2.843 2.393 -.164 0.247 0.324 0.162 0 0 1 0 -1 -1 1 1 1 0;0.419 0.027 0.103 0.055 -.257 -.023 -.171 0.594 -.195 2.9 2.435 -.167 0.207 0.385 0.16 0 0 1 0 -1 -1 0 0 1 0;0.411 0.058 0.13 0.071 -.245 -.042 -.22 0.577 -.152 2.953 2.475 -.195 0.16 0.432 0.157 0 0 1 0 -1 -1 0 0 1 0;0.397 0.087 0.157 0.086 -.231 -.055 -.266 0.55 -.123 3.003 2.514 -.241 0.105 0.464 0.154 0 0 1 0 1 0 0 0 1 0;0.383 0.111 0.178 0.096 -.216 -.065 -.306 0.517 -.1 3.049 2.551 -.283 0.046 0.483 0.151 0 0 1 0 1 0 0 0 1 0;0.368 0.132 0.193 0.102 -.2 -.072 -.339 0.48 -.082 3.091 2.586 -.321 -.012 0.491 0.149 0 0 1 0 0 0 0 0 1 0;0.353 0.149 0.206 0.105 -.184 -.079 -.365 0.443 -.065 3.129 2.621 -.359 -.069 0.49 0.146 0 0 1 0 0 0 1 0 1 0;0.337 0.157 0.221 0.104 -.167 -.089 -.384 0.408 -.04 3.164 2.653 -.403 -.122 0.484 0.143 0 0 1 0 0 1 0 0 1 0;0.323 0.163 0.233 0.1 -.151 -.097 -.397 0.373 -.021 3.196 2.685 -.446 -.171 0.47 0.14 0 0 1 0 0 1 0 0 1 0;0.31 0.167 0.242 0.093 -.137 -.102 -.403 0.34 -.005 3.224 2.714 -.485 -.214 0.452 0.137 0 0 1 0 0 1 0 0 1 0;0.297 0.169 0.249 0.083 -.125 -.106 -.404 0.311 0.007 3.248 2.743 -.521 -.25 0.432 0.135 0 0 1 0 0 1 0 0 1 0;0.286 0.17 0.252 0.071 -.115 -.11 -.4 0.286 0.017 3.27 2.769 -.553 -.282 0.411 0.132 0 0 1 0 1 1 0 0 1 0;0.278 0.171 0.251 0.056 -.108 -.113 -.392 0.266 0.028 3.288 2.795 -.573 -.307 0.391 0.129 0 0 1 0 0 1 -1 0 1 0;0.271 0.177 0.243 0.039 -.106 -.112 -.381 0.251 0.031 3.303 2.819 -.576 -.327 0.375 0.126 0 0 1 0 0 1 0 0 1 0;0.265 0.182 0.233 0.021 -.107 -.111 -.367 0.241 0.033 3.315 2.841 -.574 -.343 0.361 0.124 0 0 1 0 1 1 0 0 1 0;0.261 0.184 0.22 0.001 -.108 -.109 -.35 0.236 0.039 3.325 2.862 -.564 -.354 0.351 0.121 0 0 1 0 0 1 -1 0 1 0;0.257 0.189 0.201 -.021 -.113 -.105 -.331 0.236 0.037 3.331 2.881 -.535 -.361 0.344 0.118 0 0 1 0 0 1 0 0 1 0;0.254 0.192 0.182 -.043 -.119 -.099 -.309 0.241 0.033 3.335 2.899 -.5 -.365 0.341 0.115 0 0 1 0 1 1 0 0 1 0;0.251 0.19 0.161 -.067 -.123 -.092 -.285 0.248 0.033 3.336 2.916 -.464 -.366 0.341 0.112 0 0 1 0 0 1 -1 0 1 0;0.249 0.186 0.138 -.093 -.128 -.083 -.258 0.259 0.027 3.334 2.931 -.411 -.363 0.344 0.11 0 0 1 0 0 0 0 0 1 0;0.244 0.181 0.114 -.119 -.132 -.072 -.23 0.271 0.017 3.329 2.945 -.355 -.359 0.347 0.107 0 0 1 0 1 0 0 0 1 0;0.237 0.173 0.093 -.146 -.135 -.061 -.202 0.282 0.011 3.321 2.957 -.298 -.356 0.349 0.104 0 0 1 0 0 0 0 0 1 0;0.239 0.17 0.074 0.126 0.021 0.04 -.193 0.281 0 3.311 2.955 -.238 -.354 0.35 0.101 0 0 1 0 0 1 0 0 1 0;0.258 0.173 0.061 0.18 0.056 0.059 -.163 0.292 -.006 3.3 2.928 -.178 -.349 0.354 0.099 0 0 1 0 0 1 0 0 1 0;0.279 0.172 0.05 0.16 0.053 0.052 -.13 0.303 -.012 3.286 2.897 -.126 -.341 0.361 0.096 0 0 1 0 0 1 0 0 1 0;0.299 0.167 0.039 0.14 0.049 0.045 -.094 0.314 -.019 3.269 2.866 -.08 -.329 0.372 0.093 0 0 1 0 0 1 0 0 1 0;0.318 0.157 0.029 0.12 0.044 0.041 -.053 0.324 -.027 3.248 2.832 -.039 -.313 0.385 0.09 0 0 1 0 -1 1 -1 0 1 0;0.336 0.143 0.019 0.099 0.039 0.037 -.009 0.33 -.043 3.224 2.798 0.006 -.291 0.399 0.087 0 0 1 0 0 1 -1 0 1 0;0.352 0.124 0.007 0.078 0.036 0.033 0.04 0.33 -.071 3.197 2.761 0.062 -.264 0.411 0.085 0 0 1 0 -1 1 -1 0 1 0;0.366 0.099 -.004 0.057 0.034 0.029 0.092 0.32 -.109 3.167 2.724 0.118 -.232 0.415 0.082 0 0 1 0 -1 -1 -1 0 1 0;0.377 0.073 -.008 0.036 0.033 0.025 0.145 0.298 -.151 3.133 2.685 0.162 -.199 0.407 0.079 0 0 1 0 -1 -1 -1 0 1 0;0.383 0.049 -.006 0.014 0.035 0.02 0.195 0.263 -.192 3.095 2.644 0.188 -.166 0.381 0.076 0 0 1 0 1 -1 1 0 1 0;0.385 0.031 -.001 -.008 0.037 0.016 0.241 0.229 -.219 3.054 2.603 0.195 -.139 0.353 0.074 0 0 1 0 1 -1 -1 0 1 0;0.384 0.016 0.001 -.031 0.039 0.012 0.281 0.193 -.243 3.009 2.56 0.206 -.121 0.32 0.071 0 0 1 0 0 0 1 0 1 0;0.381 0.005 0.002 -.053 0.042 0.009 0.317 0.16 -.259 2.96 2.515 0.212 -.108 0.292 0.068 0 0 1 0 0 0 -1 0 1 0;0.375 -.006 0.004 -.075 0.044 0.005 0.351 0.126 -.272 2.908 2.469 0.213 -.096 0.263 0.065 0 0 1 0 0 0 -1 0 1 0;0.367 -.013 0.004 -.098 0.047 0.002 0.382 0.092 -.284 2.851 2.422 0.216 -.09 0.232 0.062 0 0 1 0 1 -1 1 0 1 0;0.358 -.018 0 -.121 0.05 0.003 0.408 0.074 -.295 2.791 2.373 0.228 -.09 0.222 0.06 0 0 1 0 0 0 1 0 1 0;0.346 -.021 -.005 -.143 0.053 0.005 0.434 0.064 -.303 2.728 2.323 0.241 -.091 0.224 0.057 0 0 1 0 0 0 -1 0 1 0;0.332 -.024 -.009 -.166 0.056 0.007 0.459 0.049 -.313 2.66 2.271 0.253 -.093 0.217 0.054 0 0 1 0 1 0 1 0 1 0;0.316 -.025 -.016 -.189 0.059 0.012 0.48 0.042 -.327 2.589 2.218 0.278 -.1 0.224 0.051 0 0 1 0 0 0 0 0 1 0;0.299 -.025 -.024 -.211 0.062 0.019 0.5 0.039 -.342 2.514 2.164 0.306 -.107 0.234 0.049 0 0 1 0 1 0 1 0 1 0;0.278 -.023 -.033 -.233 0.064 0.031 0.515 0.048 -.362 2.436 2.108 0.346 -.118 0.259 0.046 0 0 1 0 0 0 1 0 1 0;0.277 -.022 -.042 0.127 0.011 0.062 0.505 0.071 -.378 2.356 2.03 0.391 -.13 0.29 0.043 0 0 1 0 -1 -1 -1 0 1 0;0.285 -.022 -.046 0.105 0.008 0.059 0.522 0.078 -.395 2.274 1.94 0.42 -.139 0.302 0.04 0 0 1 0 -1 -1 -1 0 1 0;0.291 -.021 -.045 0.081 0.009 0.058 0.542 0.072 -.41 2.188 1.849 0.433 -.146 0.295 0.037 0 0 1 0 0 -1 -1 0 1 0;0.297 -.018 -.044 0.058 0.013 0.057 0.563 0.056 -.426 2.098 1.756 0.44 -.156 0.272 0.035 0 0 1 0 0 -1 -1 0 1 0;0.3 -.013 -.042 0.034 0.019 0.055 0.583 0.034 -.442 2.005 1.662 0.442 -.167 0.237 0.032 0 0 1 0 0 0 0 0 1 0;0.301 -.008 -.04 0.01 0.023 0.054 0.604 0.014 -.456 1.909 1.566 0.443 -.177 0.205 0.029 0 0 1 0 0 0 0 0 1 0;0.3 -.002 -.039 -.015 0.025 0.054 0.627 0.002 -.468 1.809 1.469 0.445 -.185 0.179 0.026 0 0 1 0 0 0 1 0 1 0;0.298 0.005 -.037 -.039 0.026 0.054 0.649 0.002 -.479 1.705 1.371 0.45 -.193 0.166 0.024 0 0 1 0 0 0 -1 0 1 0;0.293 0.011 -.035 -.063 0.027 0.054 0.672 -.007 -.49 1.598 1.272 0.453 -.199 0.147 0.021 0 0 1 0 0 1 1 0 1 0;0.286 0.015 -.034 -.087 0.027 0.055 0.694 -.009 -.502 1.487 1.171 0.461 -.205 0.14 0.018 0 0 1 0 1 0 -1 0 1 0;0.276 0.018 -.037 -.11 0.028 0.058 0.709 -.022 -.523 1.373 1.068 0.477 -.216 0.125 0.015 0 0 1 0 1 1 1 0 1 0;0.274 0.018 -.045 0.045 0.051 0.053 0.701 -.032 -.554 1.256 0.956 0.512 -.234 0.123 0.012 0 0 1 0 -1 0 -1 0 1 0;0.275 0.019 -.05 0.023 0.052 0.052 0.708 -.057 -.583 1.137 0.837 0.535 -.247 0.113 0.01 0 0 1 0 -1 0 1 0 1 0;0.275 0.02 -.052 0 0.053 0.052 0.721 -.068 -.604 1.014 0.717 0.552 -.255 0.113 0.007 0 0 1 0 0 0 -1 0 1 0;0.273 0.021 -.053 -.023 0.054 0.052 0.734 -.092 -.623 0.888 0.596 0.563 -.262 0.106 0.004 0 0 1 0 0 1 1 0 1 0;0.269 0.02 -.054 -.045 0.055 0.053 0.748 -.108 -.642 0.758 0.474 0.577 -.268 0.11 0.001 0 0 1 0 0 0 -1 0 1 0;0.268 0.018 -.058 0.038 0.076 0.042 0.741 -.141 -.662 0.626 0.346 0.592 -.276 0.107 0 0 0 1 0 1 1 1 0 0 0;0.27 0.017 -.065 0.039 0.074 0.043 0.717 -.157 -.701 0.493 0.214 0.627 -.289 0.122 0 0 0 1 0 1 0.748 1 0 0 0;0.254 0.015 -.072 0.048 0.633 1.172 0.141 -.147 -.533 0.387 0.191 0.782 -.371 0.154 0 0 0 1 0 1 0.37 0.315 0 0 0;0.309 0.047 -.069 1.045 0.753 0.609 0.023 -.166 -.507 0.32 0.187 0.829 -.41 0.174 0 0 0 1 0 -1 1 1 0 0 0;0.394 0.082 -.071 1.136 0.7 0.541 -.063 -.165 -.515 0.251 0.188 0.858 -.424 0.208 0 0 0 1 0 -1 1 1 0 0 0;0.491 0.099 -.087 1.254 0.572 0.408 -.146 -.138 -.517 0.181 0.19 0.881 -.422 0.251 0 0 0 1 0 -1 1 0.772 0 0 0;0.597 0.094 -.118 1.342 0.42 0.282 -.22 -.091 -.512 0.109 0.191 0.891 -.402 0.296 0 0 0 1 0 -1 1 0.142 0 0 0;0.714 0.085 -.087 1.269 0.178 0.064 -.153 0.08 -.32 0.047 0.19 0.947 -.376 0.327 0 0 0 1 0 -1 1 0.142 0 0 0;0.816 0.092 0.057 1.142 0.143 -.038 -.024 0.12 -.084 0.026 0.188 0.993 -.378 0.327 0 0.25 1 1 0 -1 1 0.142 0 0 0;0.902 0.094 0.118 1.074 0.161 -.032 0.019 0.099 0.018 0.025 0.187 0.999 -.376 0.33 0 0.25 1 1 0 -1 1 0.142 0 0 0;0.989 0.1 0.131 1.04 0.188 -.03 0.045 0.072 0.021 0.029 0.188 1 -.373 0.333 0 0.25 1 1 0 0 0 0 0 0 0;1.073 0.111 0.137 1.007 0.217 -.026 0.07 0.046 0.015 0.031 0.187 1 -.372 0.334 0 0.25 1 1 0 0 0 0 0 0 0;1.155 0.127 0.141 0.961 0.238 0.011 0.094 0.027 0.01 0.032 0.186 1 -.371 0.335 0 0.25 1 1 1 0 1 1 0 1 0;1.235 0.127 0.145 0.937 0.22 0.004 0.114 0.027 0.006 0.033 0.187 1 -.366 0.341 0 0.25 1 1 1 0 1 1 0 1 0;1.316 0.1 0.147 0.907 0.183 0.017 0.136 0.026 0.005 0.034 0.186 1 -.355 0.353 0 0.25 1 1 1 0 1 1 0 1 0;1.394 0.052 0.149 0.887 0.135 0.005 0.157 0.024 0.004 0.034 0.186 1 -.338 0.368 0 0.25 1 1 1 0 1 1 0 1 0;1.467 0.001 0.151 0.856 0.106 0.013 0.178 0.011 0.003 0.034 0.186 1 -.323 0.381 0 0.25 1 1 0 0 0 -1 0 1 0;1.536 -.026 0.152 0.825 0.092 0.013 0.199 0.002 0.004 0.034 0.186 1 -.315 0.388 0 0.25 1 1 0 0 0 -1 0 1 0;1.603 -.038 0.153 0.794 0.082 0.013 0.218 -.001 0.004 0.034 0.186 1 -.31 0.392 0 0.25 1 1 0 0 0 -1 0 1 0;1.667 -.042 0.154 0.763 0.076 0.013 0.237 -.002 0.004 0.034 0.186 1 -.309 0.393 0 0.25 1 1 0 0 0 -1 0 1 0;1.729 -.041 0.155 0.732 0.072 0.012 0.256 -.002 0.004 0.034 0.186 1 -.308 0.394 0 0.25 1 1 0 0 0 -1 0 1 0;1.788 -.043 0.156 0.705 0.06 0.012 0.271 0.004 0.005 0.034 0.186 1 -.307 0.395 0 0.25 1 1 1 0 1 1 0 1 0;1.844 -.093 0.157 0.684 0.014 0.011 0.284 0.015 0.005 0.034 0.186 1 -.296 0.403 0 0.25 1 1 1 0 1 1 0 1 0;1.893 -.188 0.158 0.66 -.041 0.011 0.298 0.016 0.005 0.034 0.186 1 -.276 0.417 0 0.25 1 1 1 0 1 1 0 1 0;1.933 -.299 0.159 0.63 -.081 0.011 0.313 0.004 0.005 0.034 0.186 1 -.254 0.431 0 0.25 1 1 0 0 0 0 0 0 0;1.974 -.367 0.16 0.6 -.1 0.01 0.329 -.006 0.005 0.034 0.186 1 -.242 0.438 0 0.25 1 1 0 0 0 0 0 0 0;2.016 -.41 0.16 0.572 -.114 0.01 0.344 -.008 0.006 0.034 0.186 1 -.235 0.441 0 0.25 1 1 0 0 0 0 0 0 0;2.058 -.438 0.161 0.546 -.124 0.009 0.359 -.006 0.006 0.034 0.186 1 -.232 0.443 0 0.25 1 1 0 1 0 1 0 1 0;2.1 -.459 0.162 0.52 -.131 0.009 0.373 -.004 0.006 0.034 0.186 1 -.231 0.443 0 0.25 1 1 0 1 0 1 0 1 0;2.141 -.476 0.162 0.495 -.134 0.008 0.387 -.003 0.006 0.034 0.186 1 -.231 0.443 0 0.25 1 1 0 1 0 1 0 1 0;2.18 -.491 0.159 0.472 -.136 -.189 0.4 -.002 0.155 0.039 0.186 1 -.232 0.443 0 0.25 1 1 0 -1 0 0 1 1 1;2.218 -.504 0.142 0.449 -.137 -.2 0.412 -.001 0.163 0.059 0.186 1 -.233 0.442 0 0.25 1 1 0 -1 0 0 1 1 1;2.254 -.517 0.131 0.439 -.136 -.214 0.415 -.002 0.175 0.081 0.186 1 -.234 0.442 0 0.25 0 1 0 -1 0 0 1 1 1;2.287 -.532 0.144 0.434 -.135 -.218 0.414 -.003 0.188 0.104 0.186 0.999 -.234 0.442 0 0.25 0 1 1 0 1 1 0 1 0;2.273 -.56 0.361 0.115 -.131 -.206 0.641 -.01 0.256 0.126 0.186 0.99 -.232 0.442 0 0 0 1 0 -1 0 0 1 1 1;2.16 -.585 0.803 0.143 -.129 -.168 0.579 -.016 0.373 0.147 0.186 0.939 -.224 0.442 0 0 0 1 0 1 0 0 0 1 0;1.947 -.622 1.232 0.162 -.125 -.127 0.491 -.025 0.481 0.167 0.186 0.841 -.205 0.443 0 0 0 1 0 -1 0 1 1 1 1;1.613 -.643 1.649 0.172 -.124 -.08 0.371 -.028 0.576 0.184 0.186 0.688 -.176 0.443 0 0 0 1 0 -1 0 -1 0 1 0;1.185 -.63 1.991 0.12 -.127 -.005 0.27 -.018 0.622 0.199 0.186 0.496 -.135 0.44 0 0 0 1 0 0 0 0 0 0 0;0.679 -.634 2.222 0.027 -.13 0.043 0.18 -.013 0.651 0.202 0.186 0.275 -.085 0.438 0 0 0 1 0 0 0 0 0 0 0;0.127 -.643 2.324 0.001 -.129 0.043 0.03 -.012 0.674 0.202 0.186 0.037 -.027 0.437 0 0 0 -1 1 0 1 0 0 0 0
0.258 -.003 0.198 0.429 0.069 0.619 0.462 0.038 0.017 0.027 0.258 0.999 0.49 -.099 0.135 0.25 1 1 0 -1 0 -1 0 1 0;0.293 0.013 0.247 0.39 0.109 0.593 0.487 0.035 0.024 0.03 0.319 1 0.494 -.079 0.132 0.25 1 1 0 -1 0 -1 0 1 0;0.323 0.026 0.295 0.356 0.119 0.583 0.511 0.035 0.02 0.031 0.379 1 0.495 -.073 0.129 0.25 1 1 1 0 1 1 0 1 0;0.352 0.025 0.343 0.328 0.099 0.574 0.535 0.027 0.016 0.033 0.438 1 0.493 -.086 0.127 0.25 1 1 1 0 1 1 0 1 0;0.379 0.012 0.391 0.3 0.065 0.563 0.559 0.013 0.013 0.033 0.495 1 0.488 -.11 0.124 0.25 1 1 1 0 1 1 0 1 0;0.402 -.009 0.437 0.272 0.027 0.551 0.581 -.006 0.012 0.034 0.55 1 0.48 -.139 0.121 0.25 1 1 0 0 0 -1 0 1 0;0.423 -.024 0.482 0.241 0.006 0.537 0.604 -.02 0.011 0.034 0.604 1 0.475 -.157 0.118 0.25 1 1 0 0 0 -1 0 1 0;0.441 -.033 0.514 0.21 -.013 0.319 0.626 -.021 0.163 0.049 0.657 1 0.471 -.167 0.116 0.25 1 1 -.11 0 0 0 1 1 0;0.456 -.04 0.539 0.182 -.026 0.294 0.646 -.02 0.171 0.07 0.708 1 0.469 -.173 0.113 0.25 0 1 0 0 0 0 1 1 0;0.47 -.047 0.562 0.157 -.027 0.261 0.664 -.026 0.185 0.092 0.757 1 0.467 -.178 0.11 0.25 0 1 0 0 0 0 1 1 0;0.484 -.054 0.579 0.133 -.029 0.227 0.682 -.032 0.195 0.117 0.805 1 0.465 -.182 0.107 0.25 0 1 0 1 0 0 1 1 0;0.504 -.061 0.587 0.112 -.03 0.192 0.704 -.038 0.195 0.143 0.852 1 0.464 -.187 0.104 0.25 0 1 0 1 0 0 1 1 0;0.532 -.068 0.584 0.093 -.031 0.156 0.727 -.043 0.185 0.171 0.897 0.999 0.461 -.191 0.102 0.25 0 1 0 1 0 0 1 1 0;0.561 -.074 0.574 0.074 -.031 0.144 0.75 -.048 0.15 0.199 0.94 0.997 0.459 -.196 0.099 0.25 0 1 0 0 0 0 0 1 0;0.586 -.081 0.565 0.054 -.031 0.141 0.771 -.053 0.112 0.226 0.982 0.993 0.455 -.2 0.096 0.25 0 1 0 0 0 0 0 1 0;0.607 -.088 0.545 0.029 -.032 -.055 0.794 -.058 0.221 0.267 1.023 0.989 0.451 -.203 0.093 0 0 1 0 0 0 0 1 1 0;0.628 -.084 0.52 0.019 -.032 -.055 0.805 -.057 0.182 0.311 1.062 0.983 0.448 -.207 0.093 0 0 1 0 1 -1 -1 0 0 0;0.655 -.062 0.486 -.002 -.034 -.054 0.824 -.045 0.133 0.354 1.099 0.972 0.444 -.208 0.091 0 0 1 0 1 -1 0 0 1 0;0.683 -.045 0.439 -.03 -.035 -.053 0.846 -.028 0.07 0.396 1.136 0.954 0.441 -.202 0.088 0 0 1 0 1 -1 1 0 1 0;0.708 -.042 0.387 -.057 -.035 -.051 0.863 -.009 0.001 0.437 1.17 0.933 0.436 -.189 0.085 0 0 1 0 -1 0 1 0 1 0;0.723 -.046 0.342 -.084 -.034 -.048 0.875 0.012 -.055 0.478 1.203 0.915 0.43 -.173 0.082 0 0 1 0 -1 0 0 0 1 0;0.729 -.046 0.307 -.109 -.035 -.045 0.884 0.033 -.101 0.518 1.235 0.897 0.425 -.158 0.079 0 0 1 0 1 0 -1 0 1 0;0.734 -.034 0.267 -.135 -.037 -.039 0.89 0.05 -.155 0.557 1.265 0.874 0.416 -.151 0.077 0 0 1 0 1 0 -1 0 1 0;0.735 -.024 0.225 -.161 -.04 -.03 0.891 0.062 -.213 0.597 1.294 0.847 0.405 -.149 0.074 0 0 1 0 -1 1 1 0 1 0;0.728 -.024 0.193 -.186 -.041 -.023 0.893 0.073 -.256 0.636 1.321 0.825 0.396 -.143 0.071 0 0 1 0 -1 -1 -1 0 1 0;0.717 -.012 0.172 -.211 -.045 -.017 0.896 0.084 -.291 0.675 1.347 0.809 0.391 -.142 0.068 0 0 1 0 1 -1 1 0 1 0;0.704 0.002 0.145 -.234 -.051 -.009 0.893 0.113 -.331 0.714 1.371 0.788 0.384 -.129 0.066 0 0 1 0 1 -1 1 0 1 0;0.689 0.017 0.111 -.257 -.061 0.002 0.881 0.164 -.377 0.753 1.394 0.757 0.373 -.101 0.063 0 0 1 0 -1 -1 -1 0 1 0;0.67 0.041 0.08 -.278 -.074 0.013 0.863 0.218 -.42 0.792 1.415 0.727 0.361 -.075 0.06 0 0 1 0 -1 -1 1 0 1 0;0.645 0.07 0.062 -.297 -.092 0.019 0.844 0.284 -.446 0.832 1.435 0.706 0.353 -.043 0.057 0 0 1 0 1 0 0 0 0 0;0.617 0.097 0.045 -.292 -.111 0.026 0.802 0.353 -.469 0.87 1.454 0.682 0.342 -.008 0.057 0 0 1 0 -1 0 0 0 0 0;0.588 0.119 0.032 -.287 -.129 0.031 0.758 0.415 -.486 0.907 1.471 0.66 0.329 0.024 0.057 0 0 1 0 -1 0 0 0 0 0;0.558 0.136 0.028 -.281 -.145 0.033 0.719 0.469 -.492 0.943 1.486 0.649 0.32 0.052 0.057 0 0 1 0 -1 0 0 0 1 0;0.527 0.149 0.032 -.298 -.161 0.031 0.702 0.517 -.489 0.979 1.5 0.648 0.316 0.076 0.054 0 0 1 0 1 0 0 0 1 0;0.494 0.158 0.034 -.314 -.176 0.03 0.682 0.56 -.489 1.015 1.513 0.644 0.309 0.098 0.052 0 0 1 0 -1 0 1 0 0 0;0.461 0.162 0.042 -.33 -.192 0.023 0.664 0.61 -.472 1.051 1.524 0.647 0.303 0.127 0.049 0 0 1 0 -1 0 1 0 0 0;0.427 0.159 0.057 -.324 -.207 0.007 0.633 0.67 -.426 1.087 1.534 0.659 0.299 0.167 0.049 0 0 1 0 0 0 1 0 0 0;0.394 0.15 0.074 -.318 -.22 -.015 0.601 0.732 -.361 1.121 1.542 0.67 0.293 0.212 0.049 0 0 1 0 0 0 0 0 0 0;0.362 0.138 0.085 -.312 -.23 -.035 0.568 0.781 -.301 1.154 1.549 0.677 0.287 0.249 0.049 0 0 1 0 0 0 0 0 0 0;0.332 0.124 0.092 -.306 -.238 -.052 0.535 0.819 -.25 1.185 1.554 0.68 0.279 0.28 0.049 0 0 1 0 0 0 -1 0 0 0;0.303 0.111 0.091 -.3 -.246 -.06 0.503 0.842 -.231 1.215 1.558 0.682 0.272 0.296 0.049 0 0 1 0 0 0 0 0 0 0;0.275 0.096 0.089 -.294 -.255 -.064 0.471 0.861 -.221 1.244 1.56 0.684 0.265 0.307 0.049 0 0 1 0 0 0 0 0 0 0;0.277 0.082 0.095 0.191 -.04 0.018 0.429 0.867 -.202 1.268 1.587 0.688 0.265 0.32 0.049 0 0 1 0 1 -1 -1 0 1 0;0.292 0.077 0.097 0.167 -.041 0.016 0.436 0.873 -.192 1.291 1.624 0.684 0.264 0.325 0.046 0 0 1 0 1 -1 -1 0 1 0;0.305 0.079 0.091 0.144 -.04 0.015 0.435 0.872 -.226 1.314 1.659 0.671 0.258 0.319 0.043 0 0 1 0 1 0 -1 0 1 0;0.318 0.083 0.078 0.12 -.039 0.013 0.427 0.861 -.297 1.337 1.693 0.646 0.246 0.303 0.041 0 0 1 0 1 -1 -1 0 1 0;0.328 0.092 0.056 0.097 -.038 0.012 0.405 0.836 -.399 1.361 1.725 0.603 0.227 0.275 0.038 0 0 1 0 1 0 -1 0 1 0;0.336 0.098 0.029 0.074 -.036 0.012 0.377 0.791 -.515 1.385 1.756 0.542 0.203 0.237 0.035 0 0 1 0 -1 1 0 0 1 0;0.341 0.099 0.006 0.051 -.035 0.014 0.357 0.737 -.61 1.409 1.785 0.486 0.186 0.196 0.032 0 0 1 0 -1 0 -1 0 1 0;0.344 0.097 -.014 0.028 -.034 0.018 0.344 0.661 -.704 1.434 1.813 0.431 0.174 0.146 0.029 0 0 1 0 -1 0 0 0 1 0;0.344 0.094 -.027 0.004 -.033 0.022 0.339 0.582 -.777 1.46 1.839 0.385 0.167 0.098 0.027 0 0 1 0 -1 0 0 0 1 0;0.343 0.09 -.033 -.02 -.032 0.026 0.344 0.51 -.829 1.486 1.864 0.352 0.168 0.056 0.024 0 0 1 0 -1 -1 0 0 1 0;0.339 0.089 -.033 -.044 -.031 0.029 0.357 0.449 -.863 1.513 1.888 0.334 0.174 0.023 0.021 0 0 1 0 0 0 1 0 1 0;0.334 0.09 -.029 -.062 -.031 0.03 0.368 0.423 -.875 1.54 1.91 0.332 0.181 0.009 0.019 0 0 1 0 0 0 0 0 0 0;0.328 0.091 -.024 -.064 -.032 0.031 0.366 0.406 -.882 1.566 1.93 0.334 0.188 0 0.019 0 0 1 0 0 0 0 0 0 0;0.321 0.091 -.019 -.066 -.033 0.032 0.363 0.391 -.888 1.591 1.949 0.335 0.193 -.007 0.019 0 0 1 0 1 0 0 0 0 0;0.315 0.092 -.018 -.067 -.034 0.034 0.351 0.377 -.897 1.614 1.967 0.328 0.195 -.014 0.019 0 0 1 0 0 0 0 0 0 0;0.308 0.092 -.017 -.069 -.034 0.035 0.337 0.365 -.906 1.636 1.983 0.321 0.195 -.019 0.019 0 0 1 0 0 0 0 0 0 0;0.301 0.092 -.015 -.07 -.035 0.037 0.324 0.354 -.913 1.657 1.998 0.314 0.195 -.024 0.019 0 0 1 0 0 0 0 0 0 0;0.295 0.091 -.014 -.072 -.036 0.039 0.311 0.344 -.92 1.677 2.011 0.308 0.195 -.028 0.019 0 0 1 0 0 0 0 0 0 0;0.288 0.091 -.012 -.073 -.037 0.04 0.299 0.334 -.926 1.695 2.023 0.303 0.196 -.032 0.019 0 0 1 0 0 0 1 0 0 0;0.281 0.09 -.007 -.075 -.038 0.041 0.288 0.349 -.924 1.712 2.033 0.312 0.197 -.024 0.019 0 0 1 0 0 0 -1 0 0 0;0.276 0.088 -.002 0.058 -.04 0.04 0.271 0.353 -.927 1.727 2.043 0.317 0.199 -.022 0.019 0 0 1 0 1 -1 -1 0 1 0;0.281 0.085 -.001 0.077 -.042 0.017 0.28 0.326 -.938 1.741 2.061 0.306 0.201 -.035 0.016 0 0 1 0 0 -1 -1 0 1 0;0.285 0.085 -.006 0.053 -.04 0.02 0.282 0.266 -.96 1.756 2.079 0.269 0.201 -.062 0.013 0 0 1 0 0 0 1 0 1 0;0.287 0.085 -.008 0.03 -.039 0.023 0.284 0.225 -.974 1.771 2.095 0.244 0.201 -.08 0.011 0 0 1 0 0 0 -1 0 1 0;0.287 0.086 -.011 0.007 -.038 0.026 0.286 0.179 -.986 1.786 2.11 0.214 0.203 -.099 0.008 0 0 1 0 1 0 1 0 1 0;0.285 0.086 -.015 -.016 -.038 0.028 0.282 0.149 -.997 1.802 2.124 0.188 0.2 -.111 0.005 0 0 1 0 0 0 1 0 0 0;0.283 0.086 -.015 -.017 -.038 0.029 0.257 0.163 -1 1.817 2.136 0.187 0.196 -.103 0.005 0 0 1 0 0 0 -1 0 0 0;0.28 0.086 -.017 -.018 -.039 0.031 0.233 0.162 -1.005 1.831 2.146 0.178 0.192 -.102 0.005 0 0 1 0 1 0 1 0 0 0;0.277 0.086 -.019 -.019 -.04 0.032 0.201 0.172 -1.01 1.844 2.155 0.169 0.185 -.096 0.005 0 0 1 0 0 0 -1 0 0 0;0.276 0.085 -.022 0.043 -.044 0.035 0.166 0.171 -1.017 1.854 2.165 0.155 0.177 -.095 0.005 0 0 1 0 0 0 0 0 1 0;0.278 0.083 -.025 0.021 -.044 0.037 0.156 0.157 -1.023 1.865 2.175 0.137 0.171 -.1 0.002 0 0 1 0 -1 1 1 0 0 0;0.278 0.08 -.023 -.003 -.045 0.037 0.156 0.17 -1.022 1.876 2.184 0.143 0.169 -.094 0 0 0 1 0 -1 1 1 0 0 0;0.279 0.074 -.014 -.005 -.047 0.036 0.156 0.219 -1.012 1.886 2.191 0.183 0.172 -.072 0 0 0 1 0 -1 1 1 0 0 0;0.28 0.065 0 -.009 -.05 0.033 0.173 0.297 -.989 1.894 2.197 0.251 0.182 -.038 0 0 0 1 0 -1 1 1 0 0 0;0.28 0.051 0.019 -.013 -.054 0.028 0.209 0.397 -.946 1.902 2.201 0.341 0.199 0.006 0 0 0 1 0 -1 1 0.78 0 0 0;0.279 0.031 0.039 -.018 -.057 0.021 0.262 0.503 -.879 1.908 2.204 0.443 0.223 0.054 0 0 0 1 0 -1 1 -.071 0 0 0;0.278 0.009 0.056 0.053 -.031 -.026 0.32 0.576 -.805 1.912 2.207 0.529 0.25 0.089 0 0 0 1 0 -1 1 -.071 0 0 0;0.281 -.014 0.069 0.089 -.051 -.035 0.387 0.621 -.738 1.915 2.213 0.601 0.281 0.107 0 0 0 1 0 -1 1 0.008 0 0 0;0.281 -.041 0.084 0.086 -.055 -.032 0.469 0.642 -.67 1.916 2.218 0.669 0.316 0.112 0 0 0 1 0 -1 1 -.252 0 0 0;0.276 -.071 0.103 0.082 -.06 -.027 0.563 0.635 -.603 1.917 2.221 0.735 0.355 0.1 0 0 0 1 0 -1 1 -.323 0 0 0;0.265 -.101 0.124 0.076 -.067 -.02 0.661 0.6 -.536 1.915 2.223 0.797 0.393 0.074 0 0 0 1 0 -.48 0.992 -.315 0 0 0;0.249 -.131 0.145 0.069 -.074 -.014 0.753 0.545 -.473 1.913 2.223 0.849 0.424 0.037 0 0 0 1 0 0.079 0.354 -.276 0 0 0;0.228 -.159 0.164 0.061 -.08 -.008 0.83 0.475 -.417 1.909 2.222 0.89 0.446 -.007 0 0 0 1 0 0.079 0.354 -.276 0 0 0;0.206 -.182 0.181 0.051 -.085 -.002 0.894 0.398 -.367 1.904 2.219 0.921 0.458 -.053 0 0 0 1 0 0.465 -.504 -.11 0 0 0;0.175 -.205 0.2 0.04 -.09 0.004 0.953 0.305 -.307 1.897 2.215 0.95 0.464 -.106 0 0 0 1 0 0.488 -.685 -.11 0 0 0;0.15 -.221 0.214 0.03 -.093 0.007 0.988 0.229 -.264 1.889 2.209 0.967 0.461 -.148 0 0 0 1 0 0.488 -.685 -.11 0 0 0;0.126 -.235 0.225 0.02 -.095 0.011 1.012 0.16 -.229 1.88 2.203 0.979 0.453 -.186 0 0 0 1 0 0.622 -.976 -.055 0 0 0;0.105 -.245 0.235 0.012 -.095 0.013 1.027 0.1 -.202 1.869 2.194 0.987 0.443 -.219 0 0 0 1 0 0.528 -.976 -.047 0 0 0;0.087 -.254 0.243 0.004 -.095 0.015 1.037 0.051 -.183 1.857 2.184 0.991 0.431 -.246 0 0 0 1 0 0.409 -.921 -.024 0 0 0;0.071 -.261 0.25 -.003 -.095 0.017 1.042 0.011 -.17 1.843 2.173 0.994 0.419 -.268 0 0 0 1 0 0.331 -.835 -.016 0 0 0;0.059 -.267 0.256 -.009 -.095 0.018 1.045 -.019 -.162 1.828 2.16 0.996 0.408 -.286 0 0 0 1 0 0.252 -.74 -.008 0 0 0;0.049 -.273 0.261 -.014 -.094 0.019 1.048 -.042 -.159 1.811 2.146 0.998 0.398 -.301 0 0 0 1 0 0.197 -.638 0 0 0 0;0.042 -.279 0.266 -.018 -.094 0.02 1.049 -.057 -.159 1.793 2.131 0.998 0.389 -.313 0 0 0 1 0 0.15 -.528 0 0 0 0;0.036 -.285 0.27 -.022 -.093 0.021 1.051 -.065 -.163 1.774 2.114 0.999 0.382 -.322 0 0 0 1 0 0.094 -.37 0 0 0 0;0.032 -.291 0.274 -.025 -.093 0.022 1.053 -.069 -.168 1.753 2.095 0.999 0.375 -.33 0 0 0 1 0 0.094 -.37 0 0 0 0;0.029 -.297 0.278 -.028 -.092 0.022 1.054 -.07 -.175 1.73 2.076 0.999 0.369 -.337 0 0 0 1 0 0.063 -.268 0 0 0 0;0.027 -.304 0.281 -.031 -.092 0.023 1.056 -.067 -.184 1.707 2.054 1 0.363 -.343 0 0 0 1 0 0.047 -.205 0 0 0 0;0.025 -.31 0.284 -.033 -.092 0.024 1.057 -.063 -.193 1.681 2.032 1 0.358 -.349 0 0 0 1 0 0.031 -.142 0 0 0 0;0.024 -.316 0.287 -.036 -.092 0.024 1.059 -.058 -.203 1.655 2.008 1 0.352 -.355 0 0 0 1 0 0.024 -.079 0 0 0 0;0.022 -.323 0.29 -.038 -.092 0.025 1.061 -.052 -.213 1.627 1.982 1 0.346 -.361 0 0 0 1 0 0.016 -.039 0 0 0 0;0.021 -.33 0.293 -.04 -.092 0.025 1.062 -.046 -.224 1.597 1.955 1 0.34 -.367 0 0 0 1 0 0.008 -.016 0 0 0 0;0.02 -.337 0.296 -.043 -.092 0.026 1.064 -.04 -.234 1.566 1.927 1 0.333 -.373 0 0 0 1 0 0.008 -.016 0 0 0 0;0.018 -.344 0.299 -.045 -.092 0.026 1.065 -.034 -.245 1.533 1.897 1 0.325 -.38 0 0 0 1 0 0 0.008 0 0 0 0;0.016 -.351 0.302 -.047 -.092 0.027 1.066 -.029 -.256 1.5 1.866 1 0.317 -.387 0 0 0 1 0 0 0.024 0 0 0 0;0.014 -.358 0.304 -.05 -.092 0.027 1.067 -.024 -.267 1.464 1.833 1 0.307 -.394 0 0 0 1 0 0 0.024 0 0 0 0;0.011 -.365 0.307 -.052 -.092 0.027 1.069 -.019 -.278 1.427 1.799 1 0.297 -.402 0 0 0 1 0 0 0.031 0 0 0 0;0.008 -.373 0.31 -.055 -.092 0.028 1.07 -.015 -.289 1.389 1.764 1 0.286 -.41 0 0 0 1 0 0 0.031 0 0 0 0;0.004 -.38 0.312 -.057 -.092 0.028 1.071 -.012 -.3 1.349 1.727 1 0.273 -.419 0 0 0 1 0 0 0.024 0 0 0 0;0.001 -.388 0.315 -.06 -.092 0.029 1.072 -.009 -.311 1.308 1.689 1 0.259 -.428 0 0 0 1 0 0 0.024 0 0 0 0;-.004 -.395 0.318 -.063 -.092 0.029 1.073 -.007 -.322 1.266 1.649 1 0.244 -.436 0 0 0 1 0 0 0.024 0 0 0 0;-.008 -.403 0.32 -.065 -.092 0.03 1.074 -.005 -.333 1.222 1.608 1 0.228 -.445 0 0 0 1 0 0 0.024 0 0 0 0;-.013 -.41 0.323 -.068 -.092 0.03 1.075 -.003 -.344 1.176 1.566 1 0.211 -.453 0 0 0 1 0 0 0.024 0 0 0 0;-.018 -.418 0.326 -.071 -.092 0.031 1.076 -.002 -.355 1.129 1.522 1 0.192 -.462 0 0 0 1 0 0 0.024 0 0 0 0;-.024 -.425 0.328 -.073 -.092 0.031 1.078 -.001 -.365 1.081 1.477 1 0.173 -.469 0 0 0 1 0 0 0.016 0 0 0 0;-.03 -.433 0.331 -.076 -.092 0.032 1.079 0 -.376 1.031 1.43 1 0.152 -.476 0 0 0 1 0 0 0.016 0 0 0 0;-.036 -.441 0.334 -.079 -.092 0.032 1.08 0 -.387 0.98 1.382 1 0.13 -.483 0 0 0 1 0 0 0.008 0 0 0 0;-.043 -.448 0.337 -.08 -.092 0.032 1.079 0.001 -.397 0.927 1.333 1 0.107 -.488 0 0 0 1 0 0 0.008 0 0 0 0;-.049 -.456 0.339 -.076 -.092 0.03 1.076 0.001 -.407 0.873 1.282 1 0.084 -.493 0 0 0 1 0 0 0.008 0 0 0 0;-.055 -.464 0.342 -.073 -.092 0.028 1.072 0.001 -.416 0.818 1.23 1 0.06 -.496 0 0 0 1 0 0 0.008 0 0 0 0;-.061 -.471 0.344 -.07 -.092 0.026 1.069 0.001 -.425 0.762 1.176 1 0.035 -.499 0 0 0 1 0 0 0.008 0 0 0 0;-.067 -.479 0.347 -.066 -.092 0.024 1.065 0.001 -.434 0.704 1.121 1 0.01 -.5 0 0 0 1 0 0 0.008 0 0 0 0;0.08 -.431 0.422 -.776 -.141 0.481 -.085 -.012 -.559 0.638 1.067 0.964 0.07 -.491 0 0 0 1 0 0 0 0 0 0 0;0.073 -.414 0.481 -.661 -.061 0.584 -.204 -.042 -.526 0.563 1.019 0.902 0.053 -.49 0 0 0 1 0 -1 -1 1 0 0 0;0.102 -.441 0.502 -.549 -.075 0.69 -.298 -.019 -.492 0.487 0.97 0.827 0.056 -.494 0 0 0 1 0 -1 -.827 -.205 0 0 0;0.138 -.464 0.531 -.434 -.091 0.766 -.379 -.003 -.446 0.41 0.919 0.735 0.058 -.496 0 0 0 1 0 -1 -.717 -.008 0 0 0;0.185 -.486 0.562 -.319 -.11 0.818 -.447 0.007 -.393 0.332 0.867 0.633 0.059 -.496 0 0 0 1 0 -1 -.677 0.071 0 0 0;0.242 -.509 0.592 -.209 -.13 0.85 -.503 0.012 -.337 0.252 0.813 0.529 0.062 -.496 0 0 0 1 0 -1 -.748 0.118 0 0 0;0.306 -.532 0.619 -.107 -.153 0.865 -.548 0.012 -.28 0.171 0.758 0.428 0.065 -.495 0 0 0 1 0 -1 -1 0.189 0 0 0;0.211 -.617 0.632 -.491 -.212 0.366 -.301 0.032 0.016 0.118 0.702 0.518 0.064 -.491 0 0 0 1 0 -1 -1 0.189 0 0 0;0.021 -.621 0.686 -.647 -.186 0.17 -.238 0.016 0.012 0.097 0.644 0.683 0.079 -.491 0 0.25 1 1 0 -1 -1 0.189 0 0 0;-.169 -.641 0.669 -.727 -.175 -.2 -.197 0.01 0.144 0.084 0.585 0.806 0.088 -.49 0 0.25 1 0 0 1 0 0 1 0 1;-.347 -.654 0.599 -.676 -.167 -.351 -.226 0.008 0.113 0.084 0.524 0.901 0.097 -.49 0 0.25 1 0 0 1 0 0 1 0 1;-.503 -.666 0.485 -.598 -.162 -.492 -.248 0.007 0.077 0.085 0.463 0.964 0.104 -.489 0 0.25 0 0 0 1 0 0 1 0 1;-.626 -.677 0.336 -.498 -.16 -.611 -.26 0.007 0.035 0.087 0.399 0.996 0.108 -.488 0 0.25 0 0 0 1 0 -1 1 0 1;-.665 -.622 0.34 -.224 0.025 -.665 -.439 -.199 0.05 0.088 0.335 0.984 0.117 -.479 0 0 0 0 0 1 0 -1 1 0 1;-.647 -.538 0.473 -.28 -.12 -.631 -.432 -.185 0.122 0.087 0.269 0.914 0.141 -.447 0 0 0 -1 -1 0 -1 0 0 0 1;-.592 -.45 0.611 -.364 -.246 -.552 -.408 -.155 0.21 0.086 0.201 0.794 0.184 -.403 0 0 0 0 -1 1 -1 1 0 0 0;-.516 -.372 0.724 -.026 0.307 0.168 -.334 -.08 0.319 0.09 0.215 0.693 0.23 -.367 0 0 0 0 -1 1 -1 1 0 0 0;-.394 -.313 0.825 -.069 0.296 0.146 -.254 -.062 0.359 0.102 0.254 0.592 0.293 -.328 0 0 0 0 -1 1 -1 1 0 0 0;-.281 -.297 0.89 -.108 0.3 0.165 -.199 -.092 0.361 0.105 0.292 0.534 0.357 -.28 0 0 0 0 -1 1 -1 1 0 0 0;-.11 -.193 0.964 -.13 0.306 0.167 -.116 -.077 0.381 0.112 0.328 0.394 0.418 -.22 0 0 0 0 -1 1 -1 1 0 0 0;0.065 -.026 0.997 -.121 0.318 0.144 -.043 -.032 0.4 0.118 0.363 0.209 0.457 -.174 0 0 0 0 0 0 0 -1 1 0 1;0.218 0.191 0.968 -.106 0.338 0.1 0.02 0.034 0.401 0.123 0.396 -.021 0.474 -.151 0 0 0 0 0 1 0 1 0 0 0;0.361 0.372 0.881 -.109 0.319 0.079 0.09 0.11 0.371 0.127 0.428 -.221 0.48 -.14 0 0 0 0 0 1 0 1 0 0 0;0.494 0.529 0.739 -.102 0.327 0.048 0.15 0.155 0.332 0.133 0.458 -.403 0.47 -.144 0 0 0 0 0 1 0 1 0 0 0;0.599 0.665 0.545 -.098 0.331 0.011 0.203 0.197 0.277 0.136 0.487 -.573 0.445 -.168 0 0 0 1 1 0 1 0 0 0 0;0.668 0.764 0.309 -.1 0.329 -.032 0.245 0.231 0.208 0.138 0.515 -.717 0.409 -.208 0 0 0 1 1 0 1 0 0 0 0;0.696 0.818 0.048 -.107 0.32 -.074 0.277 0.252 0.129 0.139 0.541 -.822 0.366 -.256 0 0 0 1 1 0 1 0 0 0 0
0.332 0.124 0.092 -.306 -.238 -.052 0.535 0.819 -.25 1.185 1.554 0.68 0.279 0.28 0.049 0 0 1 0 0 0 -1 0 0 0;0.303 0.111 0.091 -.3 -.246 -.06 0.503 0.842 -.231 1.215 1.558 0.682 0.272 0.296 0.049 0 0 1 0 0 0 0 0 0 0;0.275 0.096 0.089 -.294 -.255 -.064 0.471 0.861 -.221 1.244 1.56 0.684 0.265 0.307 0.049 0 0 1 0 0 0 0 0 0 0;0.277 0.082 0.095 0.191 -.04 0.018 0.429 0.867 -.202 1.268 1.587 0.688 0.265 0.32 0.049 0 0 1 0 1 -1 -1 0 1 0;0.292 0.077 0.097 0.167 -.041 0.016 0.436 0.873 -.192 1.291 1.624 0.684 0.264 0.325 0.046 0 0 1 0 1 -1 -1 0 1 0;0.305 0.079 0.091 0.144 -.04 0.015 0.435 0.872 -.226 1.314 1.659 0.671 0.258 0.319 0.043 0 0 1 0 1 0 -1 0 1 0;0.318 0.083 0.078 0.12 -.039 0.013 0.427 0.861 -.297 1.337 1.693 0.646 0.246 0.303 0.041 0 0 1 0 1 -1 -1 0 1 0;0.328 0.092 0.056 0.097 -.038 0.012 0.405 0.836 -.399 1.361 1.725 0.603 0.227 0.275 0.038 0 0 1 0 1 0 -1 0 1 0;0.336 0.098 0.029 0.074 -.036 0.012 0.377 0.791 -.515 1.385 1.756 0.542 0.203 0.237 0.035 0 0 1 0 -1 1 0 0 1 0;0.341 0.099 0.006 0.051 -.035 0.014 0.357 0.737 -.61 1.409 1.785 0.486 0.186 0.196 0.032 0 0 1 0 -1 0 -1 0 1 0;0.344 0.097 -.014 0.028 -.034 0.018 0.344 0.661 -.704 1.434 1.813 0.431 0.174 0.146 0.029 0 0 1 0 -1 0 0 0 1 0;0.344 0.094 -.027 0.004 -.033 0.022 0.339 0.582 -.777 1.46 1.839 0.385 0.167 0.098 0.027 0 0 1 0 -1 0 0 0 1 0;0.343 0.09 -.033 -.02 -.032 0.026 0.344 0.51 -.829 1.486 1.864 0.352 0.168 0.056 0.024 0 0 1 0 -1 -1 0 0 1 0;0.339 0.089 -.033 -.044 -.031 0.029 0.357 0.449 -.863 1.513 1.888 0.334 0.174 0.023 0.021 0 0 1 0 0 0 1 0 1 0;0.334 0.09 -.029 -.062 -.031 0.03 0.368 0.423 -.875 1.54 1.91 0.332 0.181 0.009 0.019 0 0 1 0 0 0 0 0 0 0;0.328 0.091 -.024 -.064 -.032 0.031 0.366 0.406 -.882 1.566 1.93 0.334 0.188 0 0.019 0 0 1 0 0 0 0 0 0 0;0.321 0.091 -.019 -.066 -.033 0.032 0.363 0.391 -.888 1.591 1.949 0.335 0.193 -.007 0.019 0 0 1 0 1 0 0 0 0 0;0.315 0.092 -.018 -.067 -.034 0.034 0.351 0.377 -.897 1.614 1.967 0.328 0.195 -.014 0.019 0 0 1 0 0 0 0 0 0 0;0.308 0.092 -.017 -.069 -.034 0.035 0.337 0.365 -.906 1.636 1.983 0.321 0.195 -.019 0.019 0 0 1 0 0 0 0 0 0 0;0.301 0.092 -.015 -.07 -.035 0.037 0.324 0.354 -.913 1.657 1.998 0.314 0.195 -.024 0.019 0 0 1 0 0 0 0 0 0 0;0.295 0.091 -.014 -.072 -.036 0.039 0.311 0.344 -.92 1.677 2.011 0.308 0.195 -.028 0.019 0 0 1 0 0 0 0 0 0 0;0.288 0.091 -.012 -.073 -.037 0.04 0.299 0.334 -.926 1.695 2.023 0.303 0.196 -.032 0.019 0 0 1 0 0 0 1 0 0 0;0.281 0.09 -.007 -.075 -.038 0.041 0.288 0.349 -.924 1.712 2.033 0.312 0.197 -.024 0.019 0 0 1 0 0 0 -1 0 0 0;0.276 0.088 -.002 0.058 -.04 0.04 0.271 0.353 -.927 1.727 2.043 0.317 0.199 -.022 0.019 0 0 1 0 1 -1 -1 0 1 0;0.281 0.085 -.001 0.077 -.042 0.017 0.28 0.326 -.938 1.741 2.061 0.306 0.201 -.035 0.016 0 0 1 0 0 -1 -1 0 1 0;0.285 0.085 -.006 0.053 -.04 0.02 0.282 0.266 -.96 1.756 2.079 0.269 0.201 -.062 0.013 0 0 1 0 0 0 1 0 1 0;0.287 0.085 -.008 0.03 -.039 0.023 0.284 0.225 -.974 1.771 2.095 0.244 0.201 -.08 0.011 0 0 1 0 0 0 -1 0 1 0;0.287 0.086 -.011 0.007 -.038 0.026 0.286 0.179 -.986 1.786 2.11 0.214 0.203 -.099 0.008 0 0 1 0 1 0 1 0 1 0;0.285 0.086 -.015 -.016 -.038 0.028 0.282 0.149 -.997 1.802 2.124 0.188 0.2 -.111 0.005 0 0 1 0 0 0 1 0 0 0;0.283 0.086 -.015 -.017 -.038 0.029 0.257 0.163 -1 1.817 2.136 0.187 0.196 -.103 0.005 0 0 1 0 0 0 -1 0 0 0;0.28 0.086 -.017 -.018 -.039 0.031 0.233 0.162 -1.005 1.831 2.146 0.178 0.192 -.102 0.005 0 0 1 0 1 0 1 0 0 0;0.277 0.086 -.019 -.019 -.04 0.032 0.201 0.172 -1.01 1.844 2.155 0.169 0.185 -.096 0.005 0 0 1 0 0 0 -1 0 0 0;0.276 0.085 -.022 0.043 -.044 0.035 0.166 0.171 -1.017 1.854 2.165 0.155 0.177 -.095 0.005 0 0 1 0 0 0 0 0 1 0;0.278 0.083 -.025 0.021 -.044 0.037 0.156 0.157 -1.023 1.865 2.175 0.137 0.171 -.1 0.002 0 0 1 0 -1 1 1 0 0 0;0.278 0.08 -.023 -.003 -.045 0.037 0.156 0.17 -1.022 1.876 2.184 0.143 0.169 -.094 0 0 0 1 0 -1 1 1 0 0 0;0.279 0.074 -.014 -.005 -.047 0.036 0.156 0.219 -1.012 1.886 2.191 0.183 0.172 -.072 0 0 0 1 0 -1 1 1 0 0 0;0.28 0.065 0 -.009 -.05 0.033 0.173 0.297 -.989 1.894 2.197 0.251 0.182 -.038 0 0 0 1 0 -1 1 1 0 0 0;0.28 0.051 0.019 -.013 -.054 0.028 0.209 0.397 -.946 1.902 2.201 0.341 0.199 0.006 0 0 0 1 0 -1 1 0.78 0 0 0;0.279 0.031 0.039 -.018 -.057 0.021 0.262 0.503 -.879 1.908 2.204 0.443 0.223 0.054 0 0 0 1 0 -1 1 -.071 0 0 0;0.278 0.009 0.056 0.053 -.031 -.026 0.32 0.576 -.805 1.912 2.207 0.529 0.25 0.089 0 0 0 1 0 -1 1 -.071 0 0 0;0.281 -.014 0.069 0.089 -.051 -.035 0.387 0.621 -.738 1.915 2.213 0.601 0.281 0.107 0 0 0 1 0 -1 1 0.008 0 0 0;0.281 -.041 0.084 0.086 -.055 -.032 0.469 0.642 -.67 1.916 2.218 0.669 0.316 0.112 0 0 0 1 0 -1 1 -.252 0 0 0;0.276 -.071 0.103 0.082 -.06 -.027 0.563 0.635 -.603 1.917 2.221 0.735 0.355 0.1 0 0 0 1 0 -1 1 -.323 0 0 0;0.265 -.101 0.124 0.076 -.067 -.02 0.661 0.6 -.536 1.915 2.223 0.797 0.393 0.074 0 0 0 1 0 -.48 0.992 -.315 0 0 0;0.249 -.131 0.145 0.069 -.074 -.014 0.753 0.545 -.473 1.913 2.223 0.849 0.424 0.037 0 0 0 1 0 0.079 0.354 -.276 0 0 0;0.228 -.159 0.164 0.061 -.08 -.008 0.83 0.475 -.417 1.909 2.222 0.89 0.446 -.007 0 0 0 1 0 0.079 0.354 -.276 0 0 0;0.206 -.182 0.181 0.051 -.085 -.002 0.894 0.398 -.367 1.904 2.219 0.921 0.458 -.053 0 0 0 1 0 0.465 -.504 -.11 0 0 0;0.175 -.205 0.2 0.04 -.09 0.004 0.953 0.305 -.307 1.897 2.215 0.95 0.464 -.106 0 0 0 1 0 0.488 -.685 -.11 0 0 0;0.15 -.221 0.214 0.03 -.093 0.007 0.988 0.229 -.264 1.889 2.209 0.967 0.461 -.148 0 0 0 1 0 0.488 -.685 -.11 0 0 0;0.126 -.235 0.225 0.02 -.095 0.011 1.012 0.16 -.229 1.88 2.203 0.979 0.453 -.186 0 0 0 1 0 0.622 -.976 -.055 0 0 0;0.105 -.245 0.235 0.012 -.095 0.013 1.027 0.1 -.202 1.869 2.194 0.987 0.443 -.219 0 0 0 1 0 0.528 -.976 -.047 0 0 0;0.087 -.254 0.243 0.004 -.095 0.015 1.037 0.051 -.183 1.857 2.184 0.991 0.431 -.246 0 0 0 1 0 0.409 -.921 -.024 0 0 0;0.071 -.261 0.25 -.003 -.095 0.017 1.042 0.011 -.17 1.843 2.173 0.994 0.419 -.268 0 0 0 1 0 0.331 -.835 -.016 0 0 0;0.059 -.267 0.256 -.009 -.095 0.018 1.045 -.019 -.162 1.828 2.16 0.996 0.408 -.286 0 0 0 1 0 0.252 -.74 -.008 0 0 0;0.049 -.273 0.261 -.014 -.094 0.019 1.048 -.042 -.159 1.811 2.146 0.998 0.398 -.301 0 0 0 1 0 0.197 -.638 0 0 0 0;0.042 -.279 0.266 -.018 -.094 0.02 1.049 -.057 -.159 1.793 2.131 0.998 0.389 -.313 0 0 0 1 0 0.15 -.528 0 0 0 0;0.036 -.285 0.27 -.022 -.093 0.021 1.051 -.065 -.163 1.774 2.114 0.999 0.382 -.322 0 0 0 1 0 0.094 -.37 0 0 0 0;0.032 -.291 0.274 -.025 -.093 0.022 1.053 -.069 -.168 1.753 2.095 0.999 0.375 -.33 0 0 0 1 0 0.094 -.37 0 0 0 0;0.029 -.297 0.278 -.028 -.092 0.022 1.054 -.07 -.175 1.73 2.076 0.999 0.369 -.337 0 0 0 1 0 0.063 -.268 0 0 0 0;0.027 -.304 0.281 -.031 -.092 0.023 1.056 -.067 -.184 1.707 2.054 1 0.363 -.343 0 0 0 1 0 0.047 -.205 0 0 0 0;0.025 -.31 0.284 -.033 -.092 0.024 1.057 -.063 -.193 1.681 2.032 1 0.358 -.349 0 0 0 1 0 0.031 -.142 0 0 0 0;0.024 -.316 0.287 -.036 -.092 0.024 1.059 -.058 -.203 1.655 2.008 1 0.352 -.355 0 0 0 1 0 0.024 -.079 0 0 0 0;0.022 -.323 0.29 -.038 -.092 0.025 1.061 -.052 -.213 1.627 1.982 1 0.346 -.361 0 0 0 1 0 0.016 -.039 0 0 0 0;0.021 -.33 0.293 -.04 -.092 0.025 1.062 -.046 -.224 1.597 1.955 1 0.34 -.367 0 0 0 1 0 0.008 -.016 0 0 0 0;0.02 -.337 0.296 -.043 -.092 0.026 1.064 -.04 -.234 1.566 1.927 1 0.333 -.373 0 0 0 1 0 0.008 -.016 0 0 0 0;0.018 -.344 0.299 -.045 -.092 0.026 1.065 -.034 -.245 1.533 1.897 1 0.325 -.38 0 0 0 1 0 0 0.008 0 0 0 0;0.016 -.351 0.302 -.047 -.092 0.027 1.066 -.029 -.256 1.5 1.866 1 0.317 -.387 0 0 0 1 0 0 0.024 0 0 0 0;0.014 -.358 0.304 -.05 -.092 0.027 1.067 -.024 -.267 1.464 1.833 1 0.307 -.394 0 0 0 1 0 0 0.024 0 0 0 0;0.011 -.365 0.307 -.052 -.092 0.027 1.069 -.019 -.278 1.427 1.799 1 0.297 -.402 0 0 0 1 0 0 0.031 0 0 0 0;0.008 -.373 0.31 -.055 -.092 0.028 1.07 -.015 -.289 1.389 1.764 1 0.286 -.41 0 0 0 1 0 0 0.031 0 0 0 0;0.004 -.38 0.312 -.057 -.092 0.028 1.071 -.012 -.3 1.349 1.727 1 0.273 -.419 0 0 0 1 0 0 0.024 0 0 0 0;0.001 -.388 0.315 -.06 -.092 0.029 1.072 -.009 -.311 1.308 1.689 1 0.259 -.428 0 0 0 1 0 0 0.024 0 0 0 0;-.004 -.395 0.318 -.063 -.092 0.029 1.073 -.007 -.322 1.266 1.649 1 0.244 -.436 0 0 0 1 0 0 0.024 0 0 0 0;-.008 -.403 0.32 -.065 -.092 0.03 1.074 -.005 -.333 1.222 1.608 1 0.228 -.445 0 0 0 1 0 0 0.024 0 0 0 0;-.013 -.41 0.323 -.068 -.092 0.03 1.075 -.003 -.344 1.176 1.566 1 0.211 -.453 0 0 0 1 0 0 0.024 0 0 0 0;-.018 -.418 0.326 -.071 -.092 0.031 1.076 -.002 -.355 1.129 1.522 1 0.192 -.462 0 0 0 1 0 0 0.024 0 0 0 0;-.024 -.425 0.328 -.073 -.092 0.031 1.078 -.001 -.365 1.081 1.477 1 0.173 -.469 0 0 0 1 0 0 0.016 0 0 0 0;-.03 -.433 0.331 -.076 -.092 0.032 1.079 0 -.376 1.031 1.43 1 0.152 -.476 0 0 0 1 0 0 0.016 0 0 0 0;-.036 -.441 0.334 -.079 -.092 0.032 1.08 0 -.387 0.98 1.382 1 0.13 -.483 0 0 0 1 0 0 0.008 0 0 0 0;-.043 -.448 0.337 -.08 -.092 0.032 1.079 0.001 -.397 0.927 1.333 1 0.107 -.488 0 0 0 1 0 0 0.008 0 0 0 0;-.049 -.456 0.339 -.076 -.092 0.03 1.076 0.001 -.407 0.873 1.282 1 0.084 -.493 0 0 0 1 0 0 0.008 0 0 0 0;-.055 -.464 0.342 -.073 -.092 0.028 1.072 0.001 -.416 0.818 1.23 1 0.06 -.496 0 0 0 1 0 0 0.008 0 0 0 0;-.061 -.471 0.344 -.07 -.092 0.026 1.069 0.001 -.425 0.762 1.176 1 0.035 -.499 0 0 0 1 0 0 0.008 0 0 0 0;-.067 -.479 0.347 -.066 -.092 0.024 1.065 0.001 -.434 0.704 1.121 1 0.01 -.5 0 0 0 1 0 0 0.008 0 0 0 0;0.08 -.431 0.422 -.776 -.141 0.481 -.085 -.012 -.559 0.638 1.067 0.964 0.07 -.491 0 0 0 1 0 0 0 0 0 0 0;0.073 -.414 0.481 -.661 -.061 0.584 -.204 -.042 -.526 0.563 1.019 0.902 0.053 -.49 0 0 0 1 0 -1 -1 1 0 0 0;0.102 -.441 0.502 -.549 -.075 0.69 -.298 -.019 -.492 0.487 0.97 0.827 0.056 -.494 0 0 0 1 0 -1 -.827 -.205 0 0 0;0.138 -.464 0.531 -.434 -.091 0.766 -.379 -.003 -.446 0.41 0.919 0.735 0.058 -.496 0 0 0 1 0 -1 -.717 -.008 0 0 0;0.185 -.486 0.562 -.319 -.11 0.818 -.447 0.007 -.393 0.332 0.867 0.633 0.059 -.496 0 0 0 1 0 -1 -.677 0.071 0 0 0;0.242 -.509 0.592 -.209 -.13 0.85 -.503 0.012 -.337 0.252 0.813 0.529 0.062 -.496 0 0 0 1 0 -1 -.748 0.118 0 0 0;0.306 -.532 0.619 -.107 -.153 0.865 -.548 0.012 -.28 0.171 0.758 0.428 0.065 -.495 0 0 0 1 0 -1 -1 0.189 0 0 0;0.211 -.617 0.632 -.491 -.212 0.366 -.301 0.032 0.016 0.118 0.702 0.518 0.064 -.491 0 0 0 1 0 -1 -1 0.189 0 0 0;0.021 -.621 0.686 -.647 -.186 0.17 -.238 0.016 0.012 0.097 0.644 0.683 0.079 -.491 0 0.25 1 1 0 -1 -1 0.189 0 0 0;-.169 -.641 0.669 -.727 -.175 -.2 -.197 0.01 0.144 0.084 0.585 0.806 0.088 -.49 0 0.25 1 0 0 1 0 0 1 0 1;-.347 -.654 0.599 -.676 -.167 -.351 -.226 0.008 0.113 0.084 0.524 0.901 0.097 -.49 0 0.25 1 0 0 1 0 0 1 0 1;-.503 -.666 0.485 -.598 -.162 -.492 -.248 0.007 0.077 0.085 0.463 0.964 0.104 -.489 0 0.25 0 0 0 1 0 0 1 0 1;-.626 -.677 0.336 -.498 -.16 -.611 -.26 0.007 0.035 0.087 0.399 0.996 0.108 -.488 0 0.25 0 0 0 1 0 -1 1 0 1;-.665 -.622 0.34 -.224 0.025 -.665 -.439 -.199 0.05 0.088 0.335 0.984 0.117 -.479 0 0 0 0 0 1 0 -1 1 0 1;-.647 -.538 0.473 -.28 -.12 -.631 -.432 -.185 0.122 0.087 0.269 0.914 0.141 -.447 0 0 0 -1 -1 0 -1 0 0 0 1;-.592 -.45 0.611 -.364 -.246 -.552 -.408 -.155 0.21 0.086 0.201 0.794 0.184 -.403 0 0 0 0 -1 1 -1 1 0 0 0;-.516 -.372 0.724 -.026 0.307 0.168 -.334 -.08 0.319 0.09 0.215 0.693 0.23 -.367 0 0 0 0 -1 1 -1 1 0 0 0;-.394 -.313 0.825 -.069 0.296 0.146 -.254 -.062 0.359 0.102 0.254 0.592 0.293 -.328 0 0 0 0 -1 1 -1 1 0 0 0;-.281 -.297 0.89 -.108 0.3 0.165 -.199 -.092 0.361 0.105 0.292 0.534 0.357 -.28 0 0 0 0 -1 1 -1 1 0 0 0;-.11 -.193 0.964 -.13 0.306 0.167 -.116 -.077 0.381 0.112 0.328 0.394 0.418 -.22 0 0 0 0 -1 1 -1 1 0 0 0;0.065 -.026 0.997 -.121 0.318 0.144 -.043 -.032 0.4 0.118 0.363 0.209 0.457 -.174 0 0 0 0 0 0 0 -1 1 0 1;0.218 0.191 0.968 -.106 0.338 0.1 0.02 0.034 0.401 0.123 0.396 -.021 0.474 -.151 0 0 0 0 0 1 0 1 0 0 0;0.361 0.372 0.881 -.109 0.319 0.079 0.09 0.11 0.371 0.127 0.428 -.221 0.48 -.14 0 0 0 0 0 1 0 1 0 0 0;0.494 0.529 0.739 -.102 0.327 0.048 0.15 0.155 0.332 0.133 0.458 -.403 0.47 -.144 0 0 0 0 0 1 0 1 0 0 0;0.599 0.665 0.545 -.098 0.331 0.011 0.203 0.197 0.277 0.136 0.487 -.573 0.445 -.168 0 0 0 1 1 0 1 0 0 0 0;0.668 0.764 0.309 -.1 0.329 -.032 0.245 0.231 0.208 0.138 0.515 -.717 0.409 -.208 0 0 0 1 1 0 1 0 0 0 0;0.696 0.818 0.048 -.107 0.32 -.074 0.277 0.252 0.129 0.139 0.541 -.822 0.366 -.256 0 0 0 1 1 0 1 0 0 0 0;0.685 0.822 -.203 -.117 0.302 -.111 0.295 0.261 0.05 0.139 0.565 -.885 0.325 -.306 0 0 0 1 1 -1 1 1 0 1 0;0.665 0.769 -.43 -.121 0.271 -.153 0.301 0.259 -.025 0.138 0.588 -.934 0.3 -.36 0 0 0 1 1 -1 1 -1 0 1 0;0.652 0.656 -.629 -.119 0.229 -.195 0.304 0.242 -.091 0.137 0.61 -.951 0.285 -.401 0 0 0 1 1 -1 1 -1 0 1 0;0.643 0.497 -.789 -.116 0.181 -.228 0.306 0.21 -.148 0.136 0.63 -.922 0.273 -.419 0 0 0 1 0 -1 0 -1 0 1 0;0.664 0.332 -.874 -.075 0.158 -.213 0.291 0.157 -.207 0.137 0.649 -.864 0.262 -.412 0 0 0 1 1 -1 1 -1 0 1 0;0.701 0.137 -.915 -.057 0.114 -.236 0.299 0.106 -.223 0.141 0.666 -.761 0.246 -.378 0 0 0 1 1 -1 1 -1 0 1 0;0.718 -.035 -.928 -.053 0.067 -.255 0.309 0.069 -.224 0.144 0.682 -.639 0.231 -.332 0 0 0 1 0 -1 0 -1 0 1 0;0.73 -.206 -.914 -.05 0.019 -.263 0.317 0.035 -.222 0.146 0.696 -.498 0.216 -.274 0 0 0 1 0 -1 0 -1 0 1 0;0.739 -.376 -.871 -.048 -.03 -.262 0.324 0.003 -.216 0.146 0.709 -.338 0.201 -.203 0 0 0 1 0 -1 0 -1 0 1 0;0.746 -.536 -.797 -.046 -.078 -.252 0.33 -.026 -.207 0.145 0.72 -.166 0.187 -.121 0 0 0 1 -1 -1 -1 -1 0 1 0;0.757 -.676 -.696 -.044 -.124 -.233 0.336 -.05 -.195 0.142 0.73 0.012 0.175 -.033 0 0 0 1 -1 -1 -1 -1 0 1 0;0.774 -.791 -.571 -.041 -.165 -.206 0.343 -.068 -.182 0.137 0.738 0.191 0.162 0.06 0 0 0 1 -1 -1 -1 -1 0 1 0;0.798 -.877 -.426 -.037 -.201 -.172 0.349 -.08 -.169 0.132 0.745 0.363 0.148 0.152 0 0 0 1 -1 -1 -1 -1 0 1 0;0.83 -.926 -.279 -.03 -.228 -.135 0.356 -.086 -.157 0.124 0.751 0.513 0.129 0.234 0 0 0 1 -1 -1 -1 0 0 1 0;0.872 -.939 -.141 -.02 -.247 -.099 0.363 -.084 -.148 0.116 0.755 0.635 0.106 0.303 0 0 0 1 -1 -1 -1 -1 0 1 0;0.923 -.92 0.013 -.007 -.26 -.058 0.372 -.078 -.137 0.105 0.757 0.747 0.074 0.367 0 0 0 1 -1 -1 -1 0 0 1 0;0.981 -.866 0.165 0.01 -.265 -.02 0.382 -.066 -.126 0.094 0.759 0.834 0.031 0.416 0 0 0 1 -1 0 -1 -1 0 1 0;1.04 -.772 0.317 0.029 -.26 0.024 0.391 -.052 -.118 0.081 0.758 0.908 -.017 0.454 0 0 0 1 -1 0 -1 0 0 1 0;1.094 -.641 0.459 0.047 -.232 0.073 0.398 -.046 -.118 0.066 0.757 0.962 -.069 0.477 0 0 0 1 -1 0 -1 -1 0 1 0;1.137 -.479 0.578 0.061 -.189 0.105 0.406 -.046 -.112 0.05 0.754 0.993 -.12 0.483 0 0 1 1 -1 1 -1 1 0 1 0;1.176 -.335 0.625 0.061 -.15 0.046 0.421 -.037 -.061 0.037 0.749 0.999 -.169 0.471 0 0.25 1 1 -1 1 -1 1 0 1 0;1.211 -.227 0.619 0.06 -.126 -.041 0.432 -.016 -.008 0.032 0.743 1 -.215 0.451 0 0.25 1 1 -1 1 -1 1 0 1 0;1.234 -.135 0.607 0.055 -.093 -.085 0.443 -.001 0.012 0.032 0.736 1 -.259 0.428 0 0.25 1 1 -1 1 -1 1 0 1 0;1.245 -.059 0.599 0.046 -.077 -.1 0.453 0.019 0.013 0.033 0.727 1 -.294 0.405 0 0.25 1 1 0 0 0 -1 0 1 0;1.249 -.019 0.59 0.033 -.058 -.113 0.463 0.023 0.011 0.033 0.716 1 -.314 0.389 0 0.25 1 1 0 0 0 -1 0 1 0;1.252 0.002 0.58 0.019 -.04 -.126 0.474 0.018 0.01 0.034 0.705 1 -.328 0.378 0 0.25 1 1 0 0 0 -1 0 1 0;1.253 -.006 0.569 0.009 -.049 -.139 0.481 0.024 0.009 0.034 0.691 1 -.332 0.374 0 0.25 1 1 1 0 1 1 0 1 0;1.252 -.058 0.556 -.003 -.065 -.153 0.489 0.018 0.009 0.034 0.677 1 -.324 0.381 0 0.25 1 1 1 0 1 1 0 1 0;1.245 -.134 0.543 -.018 -.087 -.167 0.498 0.008 0.009 0.034 0.661 1 -.309 0.393 0 0.25 1 1 0 -1 0 1 0 1 0;1.236 -.193 0.528 -.035 -.087 -.181 0.507 -.012 0.009 0.034 0.643 1 -.299 0.401 0 0.25 1 1 0 -1 0 1 0 1 0;1.228 -.228 0.512 -.049 -.097 -.195 0.516 -.015 0.009 0.034 0.624 1 -.296 0.403 0 0.25 1 1 0 -1 0 1 0 1 0;1.22 -.252 0.495 -.063 -.109 -.21 0.524 -.012 0.009 0.034 0.604 1 -.298 0.402 0 0.25 1 1 0 -1 0 1 0 1 0;1.212 -.27 0.477 -.076 -.117 -.224 0.533 -.009 0.009 0.034 0.582 1 -.302 0.399 0 0.25 1 1 0 -1 0 1 0 1 0;1.204 -.285 0.457 -.088 -.124 -.239 0.541 -.006 0.009 0.034 0.559 1 -.306 0.395 0 0.25 1 1 0 -1 0 1 0 1 0;1.196 -.298 0.437 -.099 -.128 -.253 0.549 -.004 0.009 0.034 0.534 1 -.312 0.391 0 0.25 1 1 0 -1 0 1 0 1 0;1.187 -.311 0.415 -.11 -.13 -.267 0.557 -.002 0.009 0.034 0.508 1 -.317 0.386 0 0.25 1 1 0 -1 0 1 0 1 0;1.177 -.323 0.392 -.12 -.132 -.282 0.564 -.001 0.009 0.034 0.481 1 -.323 0.382 0 0.25 1 1 0 -1 0 1 0 1 0;1.166 -.334 0.368 -.13 -.133 -.296 0.572 -.001 0.01 0.034 0.452 1 -.329 0.377 0 0.25 1 1 0 -1 0 1 0 1 0;1.154 -.346 0.342 -.14 -.133 -.31 0.579 -.001 0.01 0.034 0.422 1 -.334 0.372 0 0.25 1 1 0 -1 0 1 0 1 0
-.032 0.344 -.023 -.063 0.331 -.064 0.492 0.062 0.311 0.184 0.568 -.387 -.455 0.126 0 0 0 1 1 0 1 0 0 0 1;-.033 0.353 -.119 -.063 0.295 -.135 0.493 0.131 0.287 0.183 0.598 -.599 -.455 0.165 0 0 0 1 1 0 1 0 0 0 1;-.038 0.334 -.218 -.066 0.243 -.192 0.495 0.196 0.246 0.182 0.627 -.775 -.456 0.19 0 0 0 1 -1 0 -1 0 0 0 1;-.045 0.285 -.313 -.071 0.182 -.233 0.495 0.253 0.191 0.181 0.654 -.904 -.458 0.198 0 0 0 1 -1 0 -1 0 0 0 1;-.053 0.206 -.397 -.074 0.114 -.258 0.494 0.296 0.12 0.18 0.68 -.978 -.46 0.194 0 0 0 0 0 0 0 -1 1 0 1;-.059 0.103 -.458 -.076 0.046 -.263 0.493 0.316 0.042 0.179 0.704 -.989 -.462 0.179 0 0 0 -1 1 0 1 0 0 0 1;-.065 -.013 -.491 -.077 -.015 -.253 0.494 0.313 -.037 0.178 0.727 -.939 -.462 0.156 0 0 0 -1 1 0 1 0 0 0 1;-.072 -.139 -.492 -.079 -.069 -.229 0.496 0.291 -.112 0.176 0.748 -.83 -.462 0.124 0 0 0 0 0 -1 0 0 1 0 1;-.079 -.265 -.46 -.081 -.112 -.195 0.496 0.254 -.18 0.175 0.768 -.671 -.463 0.083 0 0 0 0 0 -1 0 0 1 0 1;-.086 -.383 -.393 -.083 -.144 -.154 0.497 0.201 -.237 0.174 0.786 -.471 -.464 0.038 0 0 0 0 0 -1 0 0 1 0 1;-.093 -.483 -.294 -.086 -.164 -.109 0.497 0.135 -.28 0.173 0.803 -.236 -.465 -.01 0 0 0 0 0 0 0 -1 1 0 1;-.101 -.557 -.166 -.088 -.172 -.063 0.497 0.059 -.305 0.172 0.819 0.019 -.466 -.057 0 0 0 0 0 0 0 -1 1 0 1;-.107 -.596 -.022 -.091 -.169 -.021 0.497 -.019 -.31 0.171 0.833 0.267 -.467 -.098 0 0 0 1 -1 0 -1 0 0 0 1;-.109 -.606 0.077 -.091 -.17 0.007 0.497 -.055 -.308 0.169 0.846 0.421 -.467 -.125 0 0 0 1 -1 -1 -1 0 0 1 0;-.105 -.606 0.164 -.09 -.169 0.032 0.498 -.079 -.304 0.166 0.857 0.543 -.465 -.149 0 0 0 1 -1 -1 -1 0 0 1 0;-.095 -.598 0.239 -.087 -.166 0.052 0.5 -.093 -.3 0.161 0.866 0.638 -.462 -.172 0 0 0 1 0 -1 0 0 0 1 0;-.087 -.587 0.305 -.085 -.162 0.069 0.502 -.102 -.297 0.155 0.875 0.711 -.458 -.19 0 0 0 1 0 -1 0 0 0 1 0;-.078 -.574 0.361 -.083 -.158 0.083 0.504 -.107 -.296 0.148 0.881 0.766 -.454 -.205 0 0 0 1 -1 -1 -1 0 0 1 0;-.066 -.561 0.41 -.079 -.154 0.095 0.506 -.105 -.297 0.138 0.887 0.809 -.448 -.221 0 0 0 1 0 -1 0 0 0 1 0;-.054 -.548 0.453 -.077 -.15 0.105 0.508 -.102 -.299 0.128 0.89 0.841 -.441 -.235 0 0 0 1 0 -1 0 0 0 1 0;-.044 -.541 0.487 -.074 -.147 0.112 0.51 -.094 -.304 0.116 0.893 0.862 -.435 -.246 0 0 0 1 0 -1 0 1 0 1 0;-.034 -.546 0.505 -.072 -.147 0.114 0.511 -.08 -.312 0.103 0.894 0.869 -.429 -.257 0 0 0 1 0 -1 0 -1 0 1 0;-.028 -.536 0.539 -.07 -.148 0.123 0.513 -.072 -.316 0.088 0.893 0.889 -.423 -.266 0 0 0 1 0 -1 0 1 0 1 0;-.032 -.505 0.589 -.073 -.141 0.122 0.523 -.075 -.299 0.072 0.891 0.921 -.416 -.276 0 0 0 1 1 0 1 1 0 1 0;-.058 -.438 0.657 -.082 -.128 0.109 0.545 -.089 -.249 0.057 0.888 0.964 -.41 -.284 0 0 0 1 1 0 1 1 0 1 0;-.123 -.371 0.703 -.096 -.133 0.079 0.574 -.082 -.162 0.043 0.883 0.993 -.404 -.292 0 0 1 1 1 0 1 1 0 1 0;-.191 -.355 0.708 -.105 -.189 -.002 0.589 -.037 -.058 0.034 0.877 1 -.404 -.295 0 0.25 1 1 1 0 1 0 0 0 0;-.235 -.368 0.695 -.111 -.239 -.081 0.591 -.01 0.011 0.032 0.869 1 -.411 -.284 0 0.25 1 1 1 0 1 0 0 0 0;-.262 -.381 0.686 -.128 -.275 -.106 0.594 -.006 0.018 0.032 0.86 1 -.425 -.263 0 0.25 1 1 1 0 1 0 0 0 0;-.296 -.39 0.676 -.151 -.307 -.12 0.598 -.011 0.016 0.033 0.85 1 -.441 -.236 0 0.25 1 1 1 1 1 1 0 1 0;-.336 -.398 0.665 -.179 -.341 -.132 0.601 -.017 0.014 0.034 0.838 1 -.457 -.204 0 0.25 1 1 1 1 1 1 0 1 0;-.381 -.403 0.652 -.211 -.377 -.145 0.603 -.023 0.012 0.034 0.824 1 -.471 -.169 0 0.25 1 1 1 1 1 1 0 1 0;-.418 -.418 0.639 -.232 -.375 -.159 0.604 -.044 0.011 0.034 0.809 1 -.478 -.146 0 0.25 1 1 -1 1 -1 1 0 1 0;-.434 -.453 0.625 -.234 -.379 -.173 0.608 -.037 0.011 0.034 0.793 1 -.477 -.148 0 0.25 1 1 -1 1 -1 1 0 1 0;-.436 -.5 0.61 -.227 -.388 -.187 0.614 -.015 0.011 0.034 0.775 1 -.472 -.164 0 0.25 1 1 0 1 0 1 0 1 0;-.443 -.543 0.594 -.225 -.399 -.201 0.619 0.004 0.01 0.034 0.756 1 -.469 -.174 0 0.25 1 1 0 1 0 1 0 1 0;-.455 -.581 0.577 -.228 -.396 -.215 0.625 0.008 0.011 0.034 0.736 1 -.467 -.179 0 0.25 1 1 0 1 0 1 0 1 0;-.47 -.617 0.559 -.233 -.39 -.229 0.63 0.007 0.011 0.034 0.714 1 -.466 -.181 0 0.25 1 1 0 1 0 1 0 1 0;-.487 -.651 0.539 -.238 -.385 -.243 0.635 0.005 0.011 0.034 0.69 1 -.466 -.181 0 0.25 1 1 0 1 0 1 0 1 0;-.506 -.684 0.518 -.244 -.381 -.258 0.64 0.004 0.011 0.034 0.666 1 -.466 -.181 0 0.25 1 1 0 1 0 1 0 1 0;-.516 -.723 0.496 -.242 -.36 -.272 0.642 -.005 0.011 0.034 0.639 1 -.464 -.187 0 0.25 1 1 -1 1 -1 1 0 1 0;-.504 -.773 0.473 -.231 -.34 -.286 0.645 -.001 0.011 0.034 0.612 1 -.456 -.205 0 0.25 1 1 -1 1 -1 1 0 1 0;-.478 -.827 0.449 -.216 -.317 -.3 0.647 0.009 0.011 0.034 0.583 1 -.445 -.229 0 0.25 1 1 -1 0 -1 0 0 1 1;-.438 -.882 0.424 -.199 -.289 -.314 0.648 0.021 0.011 0.034 0.552 1 -.429 -.256 0 0.25 1 1 -1 0 -1 0 0 1 1;-.385 -.935 0.398 -.181 -.258 -.327 0.647 0.036 0.011 0.034 0.52 1 -.41 -.286 0 0.25 1 1 -1 0 -1 0 0 1 1;-.32 -.983 0.372 -.151 -.223 -.341 0.636 0.052 0.011 0.034 0.487 1 -.386 -.318 0 0.25 1 0 -1 0 -1 -1 0 0 0;-.244 -1.023 0.344 -.12 -.176 -.355 0.62 0.062 0.01 0.034 0.452 1 -.359 -.348 0.25 0.25 1 0 -1 0 -1 -1 0 0 0;-.161 -1.052 0.315 -.097 -.119 -.368 0.607 0.066 0.01 0.034 0.416 1 -.328 -.377 0.25 0.25 1 1 -1 0 -1 0 0 0 1;-.071 -1.069 0.286 -.091 -.067 -.382 0.602 0.076 0.01 0.034 0.378 1 -.294 -.405 0.25 0.25 1 1 -1 0 -1 0 0 0 1;0.026 -1.074 0.255 -.089 -.023 -.396 0.595 0.094 0.01 0.034 0.34 1 -.255 -.43 0.25 0.25 1 1 -1 0 -1 0 0 0 1;0.127 -1.066 0.223 -.096 0.012 -.41 0.589 0.12 0.01 0.034 0.299 1 -.213 -.452 0.249 0.25 1 1 -1 -1 -1 -1 0 1 0;0.228 -1.044 0.19 -.123 0.052 -.425 0.593 0.143 0.01 0.034 0.257 1 -.167 -.471 0.247 0.25 1 1 -1 -1 -1 -1 0 1 0;0.328 -1.006 0.156 -.155 0.102 -.439 0.594 0.158 0.01 0.034 0.214 1 -.118 -.486 0.244 0.25 1 1 -1 -1 -1 -1 0 1 0;0.417 -.954 0.136 -.421 0.072 0.261 0.592 0.165 0.01 0.034 0.189 1 -.066 -.496 0.241 0.25 1 1 -1 -1 -1 -1 0 1 0;0.485 -.894 0.159 -.453 0.11 0.246 0.59 0.166 0.01 0.034 0.215 1 -.013 -.5 0.238 0.25 1 1 -1 -1 -1 -1 0 1 0;0.544 -.823 0.18 -.491 0.153 0.231 0.588 0.161 0.01 0.034 0.239 1 0.041 -.498 0.235 0.25 1 1 -1 -1 -1 -1 0 1 0;0.583 -.749 0.201 -.512 0.18 0.209 0.576 0.163 0.013 0.034 0.262 1 0.089 -.492 0.234 0.25 1 0 1 0 1 -1 0 0 0;0.582 -.697 0.222 -.508 0.223 0.188 0.56 0.144 0.005 0.036 0.284 1 0.111 -.487 0.234 0.25 1 0 1 0 1 -1 0 0 0;0.56 -.658 0.239 -.488 0.289 0.135 0.548 0.101 0.01 0.041 0.304 0.995 0.114 -.486 0.234 0.25 1 0 1 0 1 -1 0 0 0;0.528 -.623 0.251 -.466 0.357 0.114 0.54 0.052 -.015 0.048 0.322 0.984 0.108 -.485 0.234 0.25 1 0 0 -1 0 -1 0 0 0;0.504 -.575 0.262 -.445 0.409 0.031 0.528 0.013 0 0.06 0.339 0.96 0.107 -.482 0.234 0.25 1 0 0 -1 0 -1 0 0 0;0.485 -.521 0.27 -.432 0.432 -.003 0.516 -.008 -.022 0.075 0.355 0.926 0.11 -.475 0.234 0.25 1 1 0 0 0 0 0 0 0;0.466 -.465 0.27 -.448 0.433 -.09 0.521 -.016 -.001 0.094 0.369 0.887 0.116 -.467 0.234 0.25 1 1 0 0 0 0 0 0 0;0.444 -.41 0.266 -.467 0.424 -.109 0.526 -.019 -.027 0.116 0.382 0.843 0.122 -.457 0.234 0.25 1 1 0 0 0 0 0 0 0;0.422 -.353 0.254 -.493 0.419 -.197 0.532 -.028 -.002 0.141 0.393 0.786 0.134 -.443 0.233 0.25 1 1 -1 0 -1 -1 0 1 0;0.403 -.287 0.236 -.549 0.408 -.218 0.55 -.032 -.021 0.168 0.403 0.732 0.158 -.424 0.231 0.25 1 1 -1 0 -1 -1 0 1 0;0.379 -.215 0.213 -.611 0.385 -.294 0.567 -.027 0.004 0.198 0.411 0.673 0.19 -.399 0.228 0.25 1 1 -1 0 -1 -1 0 1 0;0.346 -.146 0.185 -.679 0.349 -.311 0.587 -.017 -.011 0.228 0.418 0.611 0.224 -.368 0.225 0.25 1 1 -1 0 -1 -1 0 1 0;0.299 -.082 0.156 -.739 0.314 -.363 0.603 -.013 0.004 0.258 0.424 0.549 0.255 -.332 0.222 0.25 1 1 -1 0 -1 -1 0 1 0;0.241 -.029 0.137 -.868 0.131 0.301 0.62 -.005 0.008 0.286 0.433 0.487 0.285 -.291 0.219 0.25 1 1 -1 0 -1 -1 0 1 0;0.252 -.002 0.184 0.084 -.091 0.683 0.581 0.01 -.009 0.308 0.481 0.427 0.32 -.246 0.217 0.25 1 1 -.213 0 -.213 0 0 1 0;0.256 0.021 0.24 0.053 -.024 0.661 0.601 0.018 0.007 0.328 0.525 0.384 0.333 -.209 0.214 0.25 1 1 -.213 0 -.213 0 0 1 0;0.255 0.039 0.296 0.018 0.019 0.656 0.62 0.017 0.01 0.346 0.568 0.356 0.337 -.186 0.211 0.25 1 1 0.11 0 0.11 0 0 1 0;0.256 0.059 0.347 -.009 0.056 0.642 0.639 0.008 0.012 0.361 0.609 0.322 0.339 -.169 0.208 0.25 1 1 0.26 0 0.26 0 0 1 0;0.258 0.077 0.395 -.03 0.076 0.629 0.658 -.001 0.01 0.375 0.649 0.291 0.341 -.158 0.206 0.25 1 1 0.378 0 0.378 0 0 1 0;0.259 0.095 0.441 -.051 0.088 0.618 0.676 -.011 0.007 0.389 0.687 0.255 0.341 -.151 0.203 0.25 1 1 0.433 0 0.433 0 0 1 0;0.258 0.113 0.487 -.072 0.089 0.603 0.693 -.02 0.01 0.404 0.723 0.222 0.337 -.147 0.2 0.25 1 1 0.48 0 0.48 0 0 1 0;0.254 0.126 0.534 -.095 0.078 0.594 0.708 -.027 0.013 0.421 0.759 0.198 0.331 -.147 0.197 0.25 1 1 0.496 0 0.496 0 0 1 0;0.248 0.142 0.571 -.116 0.074 0.389 0.721 -.037 0.164 0.441 0.792 0.17 0.326 -.145 0.194 0.25 1 1 -.386 0 0 0 1 1 0;0.238 0.163 0.599 -.139 0.073 0.373 0.735 -.038 0.174 0.464 0.824 0.142 0.323 -.137 0.192 0.25 1 1 0 0 0 0 1 1 0;0.226 0.185 0.624 -.162 0.083 0.348 0.749 -.047 0.19 0.486 0.855 0.115 0.32 -.128 0.189 0.25 0 1 0 0 0 0 1 1 0;0.213 0.207 0.646 -.186 0.092 0.313 0.764 -.057 0.215 0.509 0.884 0.092 0.317 -.121 0.186 0.25 0 1 0 0 0 0 1 1 0;0.197 0.227 0.666 -.21 0.099 0.278 0.778 -.068 0.239 0.53 0.912 0.072 0.315 -.115 0.183 0.25 0 1 0 1 0 0 1 1 0;0.188 0.246 0.681 -.231 0.105 0.246 0.795 -.078 0.255 0.551 0.939 0.051 0.317 -.11 0.181 0.25 0 1 0 1 0 0 1 1 0;0.187 0.264 0.692 -.249 0.11 0.234 0.816 -.089 0.247 0.571 0.963 0.03 0.324 -.106 0.178 0.25 0 1 0 1 0 0 1 1 0;0.194 0.282 0.701 -.263 0.114 0.242 0.839 -.101 0.215 0.591 0.987 0.007 0.336 -.102 0.175 0.25 0 1 0 1 0 0 1 1 0;0.21 0.298 0.707 -.274 0.118 0.255 0.864 -.113 0.171 0.61 1.009 -.019 0.352 -.1 0.172 0.25 0 1 0 1 0 0 1 1 0;0.235 0.308 0.714 -.269 0.119 0.272 0.879 -.126 0.114 0.627 1.029 -.04 0.372 -.1 0.171 0.25 0 0 0 0 0 1 0 0 0;0.26 0.291 0.733 -.252 0.11 0.293 0.881 -.141 0.053 0.644 1.048 -.023 0.389 -.111 0.171 0.25 0 1 0 1 1 1 0 0 0;0.294 0.244 0.758 -.232 0.09 0.316 0.879 -.16 -.019 0.659 1.066 0.025 0.406 -.133 0.171 0.25 0 1 0 1 1 1 0 0 0;0.344 0.167 0.78 -.206 0.061 0.342 0.868 -.179 -.109 0.673 1.082 0.095 0.422 -.165 0.171 0.25 0 1 0 1 1 1 0 0 0;0.407 0.064 0.787 -.173 0.021 0.365 0.846 -.187 -.218 0.685 1.096 0.179 0.434 -.196 0.171 0.25 0 1 0 1 -1 1 0 0 0;0.481 -.05 0.77 -.134 -.03 0.382 0.81 -.167 -.337 0.696 1.109 0.263 0.444 -.217 0.171 0.25 0 1 0 1 -1 0 0 0 0;0.575 -.13 0.714 0.186 -.027 -.114 0.551 -.168 -.079 0.705 1.121 0.298 0.448 -.222 0.171 0 0 1 0 1 -1 -1 1 0 0;0.709 -.046 0.599 0.161 -.042 -.14 0.527 -.19 -.156 0.713 1.131 0.108 0.444 -.224 0.171 0 0 1 0 1 -1 0 0 1 0;0.79 0.07 0.487 0.118 -.071 -.146 0.519 -.23 -.18 0.72 1.14 -.137 0.438 -.232 0.168 0 0 1 0 0 -1 1 0 1 0;0.845 0.16 0.358 0.079 -.099 -.138 0.514 -.273 -.183 0.727 1.147 -.365 0.434 -.241 0.165 0 0 1 0 0 -1 1 0 1 0;0.872 0.222 0.237 0.045 -.126 -.119 0.517 -.313 -.156 0.734 1.153 -.566 0.432 -.248 0.162 0 0 1 0 -1 -1 1 0 1 0;0.883 0.263 0.116 0.029 -.123 -.121 0.516 -.362 -.086 0.737 1.158 -.738 0.434 -.248 0.16 0 0 1 0 0 -1 1 0 1 0;0.885 0.273 -.01 0.002 -.142 -.099 0.53 -.378 -.024 0.737 1.161 -.869 0.436 -.244 0.157 0 0 1 0 -1 -1 1 1 1 0;0.879 0.259 -.099 -.024 -.162 -.059 0.55 -.37 0.055 0.737 1.162 -.948 0.44 -.23 0.154 0 0 1 0 -1 -1 1 1 1 0;0.872 0.225 -.165 -.048 -.17 -.012 0.572 -.341 0.137 0.736 1.162 -.975 0.444 -.206 0.151 0 0 1 0 -1 -1 1 1 1 0;0.863 0.178 -.213 -.072 -.167 0.036 0.593 -.293 0.212 0.736 1.161 -.949 0.447 -.172 0.149 0 0 1 0 -1 -1 1 1 1 0;0.854 0.122 -.244 -.097 -.151 0.08 0.614 -.228 0.275 0.735 1.158 -.874 0.449 -.128 0.146 0 0 1 0 -1 -1 1 1 1 0;0.834 0.062 -.287 -.117 -.124 0.123 0.643 -.151 0.299 0.734 1.154 -.762 0.457 -.08 0.143 0 0 1 0 0 -1 1 1 1 0;0.806 -.007 -.326 -.134 -.087 0.16 0.678 -.075 0.291 0.734 1.148 -.618 0.468 -.034 0.14 0 0 1 0 -1 -1 1 0 1 0;0.787 -.079 -.318 -.156 -.04 0.182 0.701 0 0.287 0.733 1.141 -.431 0.471 0.009 0.137 0 0 1 0 -1 0 1 1 1 0;0.771 -.144 -.282 -.181 0.011 0.19 0.72 0.072 0.274 0.732 1.132 -.219 0.473 0.049 0.135 0 0 1 0 -1 -1 1 1 1 0;0.755 -.195 -.229 -.207 0.063 0.182 0.737 0.141 0.248 0.731 1.122 0.005 0.473 0.086 0.132 0 0 1 0 -1 0 1 0 1 0;0.737 -.231 -.166 -.233 0.112 0.16 0.754 0.198 0.208 0.731 1.111 0.229 0.472 0.117 0.129 0 0 1 0 -1 0 1 0 1 0;0.717 -.249 -.099 -.259 0.154 0.126 0.771 0.244 0.155 0.73 1.098 0.441 0.472 0.141 0.126 0 0 1 0 -1 -1 1 0 1 0;0.695 -.245 -.033 -.287 0.184 0.081 0.786 0.281 0.093 0.729 1.084 0.63 0.471 0.159 0.124 0 0 1 0 -1 -1 1 0 1 0;0.672 -.223 0.026 -.315 0.199 0.03 0.8 0.305 0.023 0.729 1.068 0.785 0.47 0.171 0.121 0 0 1 0 -1 -1 1 0 1 0;0.647 -.189 0.066 -.343 0.199 -.013 0.813 0.317 -.043 0.728 1.051 0.883 0.468 0.176 0.118 0 0 1 0 -1 -1 1 0 1 0;0.62 -.153 0.084 -.37 0.189 -.036 0.823 0.327 -.09 0.726 1.032 0.926 0.465 0.18 0.115 0 0 1 0 -1 1 0 0 1 0;0.589 -.124 0.095 -.396 0.181 -.055 0.835 0.324 -.135 0.723 1.012 0.953 0.463 0.178 0.112 0 0 1 0 -1 1 -1 0 1 0;0.555 -.097 0.103 -.42 0.172 -.077 0.851 0.305 -.185 0.719 0.991 0.973 0.463 0.169 0.11 0 0 1 0 -1 0 -1 0 1 0;0.519 -.067 0.107 -.444 0.159 -.099 0.866 0.277 -.236 0.715 0.968 0.977 0.463 0.156 0.107 0 0 1 0 -1 -1 0 0 1 0;0.481 -.038 0.104 -.47 0.142 -.116 0.879 0.256 -.277 0.709 0.943 0.966 0.461 0.148 0.104 0 0 1 0 0 -1 1 0 1 0;0.441 -.012 0.096 -.497 0.125 -.123 0.889 0.255 -.302 0.703 0.918 0.955 0.458 0.15 0.101 0 0 1 0 -1 1 1 0 1 0;0.398 0.005 0.085 -.523 0.116 -.125 0.901 0.259 -.316 0.695 0.891 0.952 0.456 0.154 0.099 0 0 1 0 -1 1 -1 0 1 0;0.353 0.018 0.075 -.547 0.11 -.128 0.916 0.249 -.335 0.687 0.862 0.944 0.456 0.151 0.096 0 0 1 0 -1 1 1 0 1 0;0.307 0.025 0.065 -.565 0.112 -.129 0.93 0.237 -.344 0.677 0.832 0.942 0.457 0.147 0.094 0 0 1 0 -1 1 -1 0 0 0;0.274 0.024 0.057 0.332 0.026 -.055 0.882 0.211 -.364 0.666 0.805 0.94 0.462 0.131 0.094 0 0 1 0 -1 1 1 0 0 0;0.304 -.002 0.051 0.324 -.001 -.056 0.897 0.147 -.374 0.651 0.793 0.949 0.471 0.096 0.093 0 0 1 0 -1 -1 -1 1 1 0;0.328 -.03 0.048 0.299 -.025 -.054 0.923 0.076 -.377 0.635 0.779 0.953 0.478 0.06 0.09 0 0 1 0 -1 -1 -1 1 1 0;0.348 -.055 0.051 0.272 -.047 -.047 0.948 -.003 -.371 0.618 0.764 0.952 0.483 0.022 0.087 0 0 1 0 -1 -1 -1 0 1 0;0.363 -.078 0.064 0.245 -.065 -.035 0.972 -.087 -.346 0.601 0.747 0.946 0.488 -.015 0.085 0 0 1 0 -1 -1 0 1 1 0;0.374 -.097 0.085 0.217 -.078 -.019 0.997 -.163 -.301 0.583 0.729 0.938 0.491 -.046 0.082 0 0 1 0 -1 -1 0 1 1 0;0.381 -.114 0.109 0.189 -.086 -.003 1.018 -.223 -.249 0.563 0.71 0.928 0.492 -.07 0.079 0 0 1 0 1 -1 0 1 1 0;0.388 -.127 0.13 0.162 -.091 0.008 1.035 -.27 -.209 0.543 0.689 0.915 0.491 -.087 0.076 0 0 1 0 1 -1 0 1 1 0;0.394 -.137 0.145 0.134 -.093 0.015 1.05 -.304 -.183 0.521 0.666 0.901 0.49 -.098 0.074 0 0 1 0 1 -1 0 1 1 0;0.401 -.143 0.155 0.108 -.093 0.02 1.065 -.325 -.172 0.498 0.642 0.886 0.489 -.103 0.071 0 0 1 0 1 -1 0 1 1 0;0.41 -.146 0.159 0.083 -.092 0.023 1.08 -.336 -.177 0.474 0.617 0.871 0.489 -.103 0.068 0 0 1 0 1 -1 0 1 1 0;0.42 -.145 0.157 0.077 -.095 0.021 1.084 -.331 -.196 0.449 0.591 0.856 0.49 -.099 0.065 0 0 1 0 1 -1 0 1 1 0;0.434 -.141 0.148 0.077 -.1 0.016 1.082 -.314 -.23 0.423 0.562 0.84 0.491 -.089 0.062 0 0 1 0 1 -1 0 1 1 0;0.449 -.133 0.136 0.079 -.103 0.011 1.081 -.287 -.268 0.397 0.533 0.824 0.492 -.075 0.06 0 0 1 0 -1 -1 0 1 1 0;0.464 -.121 0.128 0.081 -.105 0.005 1.084 -.249 -.293 0.37 0.502 0.812 0.493 -.056 0.057 0 0 1 0 -1 -1 0 1 1 0;0.477 -.11 0.124 0.086 -.103 0.002 1.088 -.206 -.311 0.342 0.47 0.811 0.495 -.034 0.056 0 0 1 0 -.732 0.74 1 0 0 0;0.488 -.106 0.119 0.091 -.1 -.003 1.091 -.159 -.327 0.313 0.436 0.834 0.496 -.013 0.056 0 0 1 0 -.512 0.693 1 0 0 0;0.498 -.109 0.114 0.094 -.097 -.01 1.094 -.111 -.338 0.282 0.401 0.87 0.496 0.005 0.056 0 0 1 0 -.346 0.654 0.52 0 0 0;0.507 -.114 0.109 0.098 -.095 -.017 1.096 -.068 -.343 0.25 0.364 0.903 0.496 0.02 0.056 0 0 1 0 -.213 0.598 0.11 0 0 0;0.516 -.121 0.106 0.101 -.092 -.023 1.097 -.034 -.343 0.217 0.326 0.929 0.497 0.031 0.056 0 0 1 0 -.126 0.535 0.031 0 0 0;0.524 -.13 0.103 0.103 -.089 -.028 1.098 -.008 -.341 0.182 0.287 0.949 0.497 0.038 0.056 0 0 1 0 -.039 0.441 0 0 0 0;0.532 -.14 0.1 0.105 -.087 -.032 1.099 0.01 -.338 0.146 0.246 0.963 0.497 0.043 0.056 0 0 1 0 0.016 0.346 0 0 0 0;0.54 -.15 0.096 0.107 -.086 -.035 1.099 0.022 -.336 0.109 0.204 0.974 0.497 0.044 0.056 0 0 1 0 0.016 0.346 0 0 0 0;0.539 -.158 0.122 -.114 0.026 0.658 1.1 0.028 -.335 0.071 0.195 0.981 0.498 0.044 0.056 0 0 1 0 0.016 0.346 0 0 0 0;0.523 -.175 0.171 -.137 -.047 0.514 1.11 0.062 -.201 0.038 0.22 0.996 0.498 0.045 0.056 0.25 1 1 -1 0 -1 0 0 0 0;0.511 -.184 0.194 -.138 -.028 0.241 1.106 0.049 0.013 0.027 0.243 1 0.497 0.054 0.056 0.25 1 1 -1 0 -1 0 0 0 0;0.507 -.164 0.208 -.136 0.034 0.187 1.102 0.04 0.039 0.029 0.265 1 0.494 0.075 0.056 0.25 1 1 -1 0 -1 0 0 0 0
-.191 -.355 0.708 -.105 -.189 -.002 0.589 -.037 -.058 0.034 0.877 1 -.404 -.295 0 0.25 1 1 1 0 1 0 0 0 0;-.235 -.368 0.695 -.111 -.239 -.081 0.591 -.01 0.011 0.032 0.869 1 -.411 -.284 0 0.25 1 1 1 0 1 0 0 0 0;-.262 -.381 0.686 -.128 -.275 -.106 0.594 -.006 0.018 0.032 0.86 1 -.425 -.263 0 0.25 1 1 1 0 1 0 0 0 0;-.296 -.39 0.676 -.151 -.307 -.12 0.598 -.011 0.016 0.033 0.85 1 -.441 -.236 0 0.25 1 1 1 1 1 1 0 1 0;-.336 -.398 0.665 -.179 -.341 -.132 0.601 -.017 0.014 0.034 0.838 1 -.457 -.204 0 0.25 1 1 1 1 1 1 0 1 0;-.381 -.403 0.652 -.211 -.377 -.145 0.603 -.023 0.012 0.034 0.824 1 -.471 -.169 0 0.25 1 1 1 1 1 1 0 1 0;-.418 -.418 0.639 -.232 -.375 -.159 0.604 -.044 0.011 0.034 0.809 1 -.478 -.146 0 0.25 1 1 -1 1 -1 1 0 1 0;-.434 -.453 0.625 -.234 -.379 -.173 0.608 -.037 0.011 0.034 0.793 1 -.477 -.148 0 0.25 1 1 -1 1 -1 1 0 1 0;-.436 -.5 0.61 -.227 -.388 -.187 0.614 -.015 0.011 0.034 0.775 1 -.472 -.164 0 0.25 1 1 0 1 0 1 0 1 0;-.443 -.543 0.594 -.225 -.399 -.201 0.619 0.004 0.01 0.034 0.756 1 -.469 -.174 0 0.25 1 1 0 1 0 1 0 1 0;-.455 -.581 0.577 -.228 -.396 -.215 0.625 0.008 0.011 0.034 0.736 1 -.467 -.179 0 0.25 1 1 0 1 0 1 0 1 0;-.47 -.617 0.559 -.233 -.39 -.229 0.63 0.007 0.011 0.034 0.714 1 -.466 -.181 0 0.25 1 1 0 1 0 1 0 1 0;-.487 -.651 0.539 -.238 -.385 -.243 0.635 0.005 0.011 0.034 0.69 1 -.466 -.181 0 0.25 1 1 0 1 0 1 0 1 0;-.506 -.684 0.518 -.244 -.381 -.258 0.64 0.004 0.011 0.034 0.666 1 -.466 -.181 0 0.25 1 1 0 1 0 1 0 1 0;-.516 -.723 0.496 -.242 -.36 -.272 0.642 -.005 0.011 0.034 0.639 1 -.464 -.187 0 0.25 1 1 -1 1 -1 1 0 1 0;-.504 -.773 0.473 -.231 -.34 -.286 0.645 -.001 0.011 0.034 0.612 1 -.456 -.205 0 0.25 1 1 -1 1 -1 1 0 1 0;-.478 -.827 0.449 -.216 -.317 -.3 0.647 0.009 0.011 0.034 0.583 1 -.445 -.229 0 0.25 1 1 -1 0 -1 0 0 1 1;-.438 -.882 0.424 -.199 -.289 -.314 0.648 0.021 0.011 0.034 0.552 1 -.429 -.256 0 0.25 1 1 -1 0 -1 0 0 1 1;-.385 -.935 0.398 -.181 -.258 -.327 0.647 0.036 0.011 0.034 0.52 1 -.41 -.286 0 0.25 1 1 -1 0 -1 0 0 1 1;-.32 -.983 0.372 -.151 -.223 -.341 0.636 0.052 0.011 0.034 0.487 1 -.386 -.318 0 0.25 1 0 -1 0 -1 -1 0 0 0;-.244 -1.023 0.344 -.12 -.176 -.355 0.62 0.062 0.01 0.034 0.452 1 -.359 -.348 0.25 0.25 1 0 -1 0 -1 -1 0 0 0;-.161 -1.052 0.315 -.097 -.119 -.368 0.607 0.066 0.01 0.034 0.416 1 -.328 -.377 0.25 0.25 1 1 -1 0 -1 0 0 0 1;-.071 -1.069 0.286 -.091 -.067 -.382 0.602 0.076 0.01 0.034 0.378 1 -.294 -.405 0.25 0.25 1 1 -1 0 -1 0 0 0 1;0.026 -1.074 0.255 -.089 -.023 -.396 0.595 0.094 0.01 0.034 0.34 1 -.255 -.43 0.25 0.25 1 1 -1 0 -1 0 0 0 1;0.127 -1.066 0.223 -.096 0.012 -.41 0.589 0.12 0.01 0.034 0.299 1 -.213 -.452 0.249 0.25 1 1 -1 -1 -1 -1 0 1 0;0.228 -1.044 0.19 -.123 0.052 -.425 0.593 0.143 0.01 0.034 0.257 1 -.167 -.471 0.247 0.25 1 1 -1 -1 -1 -1 0 1 0;0.328 -1.006 0.156 -.155 0.102 -.439 0.594 0.158 0.01 0.034 0.214 1 -.118 -.486 0.244 0.25 1 1 -1 -1 -1 -1 0 1 0;0.417 -.954 0.136 -.421 0.072 0.261 0.592 0.165 0.01 0.034 0.189 1 -.066 -.496 0.241 0.25 1 1 -1 -1 -1 -1 0 1 0;0.485 -.894 0.159 -.453 0.11 0.246 0.59 0.166 0.01 0.034 0.215 1 -.013 -.5 0.238 0.25 1 1 -1 -1 -1 -1 0 1 0;0.544 -.823 0.18 -.491 0.153 0.231 0.588 0.161 0.01 0.034 0.239 1 0.041 -.498 0.235 0.25 1 1 -1 -1 -1 -1 0 1 0;0.583 -.749 0.201 -.512 0.18 0.209 0.576 0.163 0.013 0.034 0.262 1 0.089 -.492 0.234 0.25 1 0 1 0 1 -1 0 0 0;0.582 -.697 0.222 -.508 0.223 0.188 0.56 0.144 0.005 0.036 0.284 1 0.111 -.487 0.234 0.25 1 0 1 0 1 -1 0 0 0;0.56 -.658 0.239 -.488 0.289 0.135 0.548 0.101 0.01 0.041 0.304 0.995 0.114 -.486 0.234 0.25 1 0 1 0 1 -1 0 0 0;0.528 -.623 0.251 -.466 0.357 0.114 0.54 0.052 -.015 0.048 0.322 0.984 0.108 -.485 0.234 0.25 1 0 0 -1 0 -1 0 0 0;0.504 -.575 0.262 -.445 0.409 0.031 0.528 0.013 0 0.06 0.339 0.96 0.107 -.482 0.234 0.25 1 0 0 -1 0 -1 0 0 0;0.485 -.521 0.27 -.432 0.432 -.003 0.516 -.008 -.022 0.075 0.355 0.926 0.11 -.475 0.234 0.25 1 1 0 0 0 0 0 0 0;0.466 -.465 0.27 -.448 0.433 -.09 0.521 -.016 -.001 0.094 0.369 0.887 0.116 -.467 0.234 0.25 1 1 0 0 0 0 0 0 0;0.444 -.41 0.266 -.467 0.424 -.109 0.526 -.019 -.027 0.116 0.382 0.843 0.122 -.457 0.234 0.25 1 1 0 0 0 0 0 0 0;0.422 -.353 0.254 -.493 0.419 -.197 0.532 -.028 -.002 0.141 0.393 0.786 0.134 -.443 0.233 0.25 1 1 -1 0 -1 -1 0 1 0;0.403 -.287 0.236 -.549 0.408 -.218 0.55 -.032 -.021 0.168 0.403 0.732 0.158 -.424 0.231 0.25 1 1 -1 0 -1 -1 0 1 0;0.379 -.215 0.213 -.611 0.385 -.294 0.567 -.027 0.004 0.198 0.411 0.673 0.19 -.399 0.228 0.25 1 1 -1 0 -1 -1 0 1 0;0.346 -.146 0.185 -.679 0.349 -.311 0.587 -.017 -.011 0.228 0.418 0.611 0.224 -.368 0.225 0.25 1 1 -1 0 -1 -1 0 1 0;0.299 -.082 0.156 -.739 0.314 -.363 0.603 -.013 0.004 0.258 0.424 0.549 0.255 -.332 0.222 0.25 1 1 -1 0 -1 -1 0 1 0;0.241 -.029 0.137 -.868 0.131 0.301 0.62 -.005 0.008 0.286 0.433 0.487 0.285 -.291 0.219 0.25 1 1 -1 0 -1 -1 0 1 0;0.252 -.002 0.184 0.084 -.091 0.683 0.581 0.01 -.009 0.308 0.481 0.427 0.32 -.246 0.217 0.25 1 1 -.213 0 -.213 0 0 1 0;0.256 0.021 0.24 0.053 -.024 0.661 0.601 0.018 0.007 0.328 0.525 0.384 0.333 -.209 0.214 0.25 1 1 -.213 0 -.213 0 0 1 0;0.255 0.039 0.296 0.018 0.019 0.656 0.62 0.017 0.01 0.346 0.568 0.356 0.337 -.186 0.211 0.25 1 1 0.11 0 0.11 0 0 1 0;0.256 0.059 0.347 -.009 0.056 0.642 0.639 0.008 0.012 0.361 0.609 0.322 0.339 -.169 0.208 0.25 1 1 0.26 0 0.26 0 0 1 0;0.258 0.077 0.395 -.03 0.076 0.629 0.658 -.001 0.01 0.375 0.649 0.291 0.341 -.158 0.206 0.25 1 1 0.378 0 0.378 0 0 1 0;0.259 0.095 0.441 -.051 0.088 0.618 0.676 -.011 0.007 0.389 0.687 0.255 0.341 -.151 0.203 0.25 1 1 0.433 0 0.433 0 0 1 0;0.258 0.113 0.487 -.072 0.089 0.603 0.693 -.02 0.01 0.404 0.723 0.222 0.337 -.147 0.2 0.25 1 1 0.48 0 0.48 0 0 1 0;0.254 0.126 0.534 -.095 0.078 0.594 0.708 -.027 0.013 0.421 0.759 0.198 0.331 -.147 0.197 0.25 1 1 0.496 0 0.496 0 0 1 0;0.248 0.142 0.571 -.116 0.074 0.389 0.721 -.037 0.164 0.441 0.792 0.17 0.326 -.145 0.194 0.25 1 1 -.386 0 0 0 1 1 0;0.238 0.163 0.599 -.139 0.073 0.373 0.735 -.038 0.174 0.464 0.824 0.142 0.323 -.137 0.192 0.25 1 1 0 0 0 0 1 1 0;0.226 0.185 0.624 -.162 0.083 0.348 0.749 -.047 0.19 0.486 0.855 0.115 0.32 -.128 0.189 0.25 0 1 0 0 0 0 1 1 0;0.213 0.207 0.646 -.186 0.092 0.313 0.764 -.057 0.215 0.509 0.884 0.092 0.317 -.121 0.186 0.25 0 1 0 0 0 0 1 1 0;0.197 0.227 0.666 -.21 0.099 0.278 0.778 -.068 0.239 0.53 0.912 0.072 0.315 -.115 0.183 0.25 0 1 0 1 0 0 1 1 0;0.188 0.246 0.681 -.231 0.105 0.246 0.795 -.078 0.255 0.551 0.939 0.051 0.317 -.11 0.181 0.25 0 1 0 1 0 0 1 1 0;0.187 0.264 0.692 -.249 0.11 0.234 0.816 -.089 0.247 0.571 0.963 0.03 0.324 -.106 0.178 0.25 0 1 0 1 0 0 1 1 0;0.194 0.282 0.701 -.263 0.114 0.242 0.839 -.101 0.215 0.591 0.987 0.007 0.336 -.102 0.175 0.25 0 1 0 1 0 0 1 1 0;0.21 0.298 0.707 -.274 0.118 0.255 0.864 -.113 0.171 0.61 1.009 -.019 0.352 -.1 0.172 0.25 0 1 0 1 0 0 1 1 0;0.235 0.308 0.714 -.269 0.119 0.272 0.879 -.126 0.114 0.627 1.029 -.04 0.372 -.1 0.171 0.25 0 0 0 0 0 1 0 0 0;0.26 0.291 0.733 -.252 0.11 0.293 0.881 -.141 0.053 0.644 1.048 -.023 0.389 -.111 0.171 0.25 0 1 0 1 1 1 0 0 0;0.294 0.244 0.758 -.232 0.09 0.316 0.879 -.16 -.019 0.659 1.066 0.025 0.406 -.133 0.171 0.25 0 1 0 1 1 1 0 0 0;0.344 0.167 0.78 -.206 0.061 0.342 0.868 -.179 -.109 0.673 1.082 0.095 0.422 -.165 0.171 0.25 0 1 0 1 1 1 0 0 0;0.407 0.064 0.787 -.173 0.021 0.365 0.846 -.187 -.218 0.685 1.096 0.179 0.434 -.196 0.171 0.25 0 1 0 1 -1 1 0 0 0;0.481 -.05 0.77 -.134 -.03 0.382 0.81 -.167 -.337 0.696 1.109 0.263 0.444 -.217 0.171 0.25 0 1 0 1 -1 0 0 0 0;0.575 -.13 0.714 0.186 -.027 -.114 0.551 -.168 -.079 0.705 1.121 0.298 0.448 -.222 0.171 0 0 1 0 1 -1 -1 1 0 0;0.709 -.046 0.599 0.161 -.042 -.14 0.527 -.19 -.156 0.713 1.131 0.108 0.444 -.224 0.171 0 0 1 0 1 -1 0 0 1 0;0.79 0.07 0.487 0.118 -.071 -.146 0.519 -.23 -.18 0.72 1.14 -.137 0.438 -.232 0.168 0 0 1 0 0 -1 1 0 1 0;0.845 0.16 0.358 0.079 -.099 -.138 0.514 -.273 -.183 0.727 1.147 -.365 0.434 -.241 0.165 0 0 1 0 0 -1 1 0 1 0;0.872 0.222 0.237 0.045 -.126 -.119 0.517 -.313 -.156 0.734 1.153 -.566 0.432 -.248 0.162 0 0 1 0 -1 -1 1 0 1 0;0.883 0.263 0.116 0.029 -.123 -.121 0.516 -.362 -.086 0.737 1.158 -.738 0.434 -.248 0.16 0 0 1 0 0 -1 1 0 1 0;0.885 0.273 -.01 0.002 -.142 -.099 0.53 -.378 -.024 0.737 1.161 -.869 0.436 -.244 0.157 0 0 1 0 -1 -1 1 1 1 0;0.879 0.259 -.099 -.024 -.162 -.059 0.55 -.37 0.055 0.737 1.162 -.948 0.44 -.23 0.154 0 0 1 0 -1 -1 1 1 1 0;0.872 0.225 -.165 -.048 -.17 -.012 0.572 -.341 0.137 0.736 1.162 -.975 0.444 -.206 0.151 0 0 1 0 -1 -1 1 1 1 0;0.863 0.178 -.213 -.072 -.167 0.036 0.593 -.293 0.212 0.736 1.161 -.949 0.447 -.172 0.149 0 0 1 0 -1 -1 1 1 1 0;0.854 0.122 -.244 -.097 -.151 0.08 0.614 -.228 0.275 0.735 1.158 -.874 0.449 -.128 0.146 0 0 1 0 -1 -1 1 1 1 0;0.834 0.062 -.287 -.117 -.124 0.123 0.643 -.151 0.299 0.734 1.154 -.762 0.457 -.08 0.143 0 0 1 0 0 -1 1 1 1 0;0.806 -.007 -.326 -.134 -.087 0.16 0.678 -.075 0.291 0.734 1.148 -.618 0.468 -.034 0.14 0 0 1 0 -1 -1 1 0 1 0;0.787 -.079 -.318 -.156 -.04 0.182 0.701 0 0.287 0.733 1.141 -.431 0.471 0.009 0.137 0 0 1 0 -1 0 1 1 1 0;0.771 -.144 -.282 -.181 0.011 0.19 0.72 0.072 0.274 0.732 1.132 -.219 0.473 0.049 0.135 0 0 1 0 -1 -1 1 1 1 0;0.755 -.195 -.229 -.207 0.063 0.182 0.737 0.141 0.248 0.731 1.122 0.005 0.473 0.086 0.132 0 0 1 0 -1 0 1 0 1 0;0.737 -.231 -.166 -.233 0.112 0.16 0.754 0.198 0.208 0.731 1.111 0.229 0.472 0.117 0.129 0 0 1 0 -1 0 1 0 1 0;0.717 -.249 -.099 -.259 0.154 0.126 0.771 0.244 0.155 0.73 1.098 0.441 0.472 0.141 0.126 0 0 1 0 -1 -1 1 0 1 0;0.695 -.245 -.033 -.287 0.184 0.081 0.786 0.281 0.093 0.729 1.084 0.63 0.471 0.159 0.124 0 0 1 0 -1 -1 1 0 1 0;0.672 -.223 0.026 -.315 0.199 0.03 0.8 0.305 0.023 0.729 1.068 0.785 0.47 0.171 0.121 0 0 1 0 -1 -1 1 0 1 0;0.647 -.189 0.066 -.343 0.199 -.013 0.813 0.317 -.043 0.728 1.051 0.883 0.468 0.176 0.118 0 0 1 0 -1 -1 1 0 1 0;0.62 -.153 0.084 -.37 0.189 -.036 0.823 0.327 -.09 0.726 1.032 0.926 0.465 0.18 0.115 0 0 1 0 -1 1 0 0 1 0;0.589 -.124 0.095 -.396 0.181 -.055 0.835 0.324 -.135 0.723 1.012 0.953 0.463 0.178 0.112 0 0 1 0 -1 1 -1 0 1 0;0.555 -.097 0.103 -.42 0.172 -.077 0.851 0.305 -.185 0.719 0.991 0.973 0.463 0.169 0.11 0 0 1 0 -1 0 -1 0 1 0;0.519 -.067 0.107 -.444 0.159 -.099 0.866 0.277 -.236 0.715 0.968 0.977 0.463 0.156 0.107 0 0 1 0 -1 -1 0 0 1 0;0.481 -.038 0.104 -.47 0.142 -.116 0.879 0.256 -.277 0.709 0.943 0.966 0.461 0.148 0.104 0 0 1 0 0 -1 1 0 1 0;0.441 -.012 0.096 -.497 0.125 -.123 0.889 0.255 -.302 0.703 0.918 0.955 0.458 0.15 0.101 0 0 1 0 -1 1 1 0 1 0;0.398 0.005 0.085 -.523 0.116 -.125 0.901 0.259 -.316 0.695 0.891 0.952 0.456 0.154 0.099 0 0 1 0 -1 1 -1 0 1 0;0.353 0.018 0.075 -.547 0.11 -.128 0.916 0.249 -.335 0.687 0.862 0.944 0.456 0.151 0.096 0 0 1 0 -1 1 1 0 1 0;0.307 0.025 0.065 -.565 0.112 -.129 0.93 0.237 -.344 0.677 0.832 0.942 0.457 0.147 0.094 0 0 1 0 -1 1 -1 0 0 0;0.274 0.024 0.057 0.332 0.026 -.055 0.882 0.211 -.364 0.666 0.805 0.94 0.462 0.131 0.094 0 0 1 0 -1 1 1 0 0 0;0.304 -.002 0.051 0.324 -.001 -.056 0.897 0.147 -.374 0.651 0.793 0.949 0.471 0.096 0.093 0 0 1 0 -1 -1 -1 1 1 0;0.328 -.03 0.048 0.299 -.025 -.054 0.923 0.076 -.377 0.635 0.779 0.953 0.478 0.06 0.09 0 0 1 0 -1 -1 -1 1 1 0;0.348 -.055 0.051 0.272 -.047 -.047 0.948 -.003 -.371 0.618 0.764 0.952 0.483 0.022 0.087 0 0 1 0 -1 -1 -1 0 1 0;0.363 -.078 0.064 0.245 -.065 -.035 0.972 -.087 -.346 0.601 0.747 0.946 0.488 -.015 0.085 0 0 1 0 -1 -1 0 1 1 0;0.374 -.097 0.085 0.217 -.078 -.019 0.997 -.163 -.301 0.583 0.729 0.938 0.491 -.046 0.082 0 0 1 0 -1 -1 0 1 1 0;0.381 -.114 0.109 0.189 -.086 -.003 1.018 -.223 -.249 0.563 0.71 0.928 0.492 -.07 0.079 0 0 1 0 1 -1 0 1 1 0;0.388 -.127 0.13 0.162 -.091 0.008 1.035 -.27 -.209 0.543 0.689 0.915 0.491 -.087 0.076 0 0 1 0 1 -1 0 1 1 0;0.394 -.137 0.145 0.134 -.093 0.015 1.05 -.304 -.183 0.521 0.666 0.901 0.49 -.098 0.074 0 0 1 0 1 -1 0 1 1 0;0.401 -.143 0.155 0.108 -.093 0.02 1.065 -.325 -.172 0.498 0.642 0.886 0.489 -.103 0.071 0 0 1 0 1 -1 0 1 1 0;0.41 -.146 0.159 0.083 -.092 0.023 1.08 -.336 -.177 0.474 0.617 0.871 0.489 -.103 0.068 0 0 1 0 1 -1 0 1 1 0;0.42 -.145 0.157 0.077 -.095 0.021 1.084 -.331 -.196 0.449 0.591 0.856 0.49 -.099 0.065 0 0 1 0 1 -1 0 1 1 0;0.434 -.141 0.148 0.077 -.1 0.016 1.082 -.314 -.23 0.423 0.562 0.84 0.491 -.089 0.062 0 0 1 0 1 -1 0 1 1 0;0.449 -.133 0.136 0.079 -.103 0.011 1.081 -.287 -.268 0.397 0.533 0.824 0.492 -.075 0.06 0 0 1 0 -1 -1 0 1 1 0;0.464 -.121 0.128 0.081 -.105 0.005 1.084 -.249 -.293 0.37 0.502 0.812 0.493 -.056 0.057 0 0 1 0 -1 -1 0 1 1 0;0.477 -.11 0.124 0.086 -.103 0.002 1.088 -.206 -.311 0.342 0.47 0.811 0.495 -.034 0.056 0 0 1 0 -.732 0.74 1 0 0 0;0.488 -.106 0.119 0.091 -.1 -.003 1.091 -.159 -.327 0.313 0.436 0.834 0.496 -.013 0.056 0 0 1 0 -.512 0.693 1 0 0 0;0.498 -.109 0.114 0.094 -.097 -.01 1.094 -.111 -.338 0.282 0.401 0.87 0.496 0.005 0.056 0 0 1 0 -.346 0.654 0.52 0 0 0;0.507 -.114 0.109 0.098 -.095 -.017 1.096 -.068 -.343 0.25 0.364 0.903 0.496 0.02 0.056 0 0 1 0 -.213 0.598 0.11 0 0 0;0.516 -.121 0.106 0.101 -.092 -.023 1.097 -.034 -.343 0.217 0.326 0.929 0.497 0.031 0.056 0 0 1 0 -.126 0.535 0.031 0 0 0;0.524 -.13 0.103 0.103 -.089 -.028 1.098 -.008 -.341 0.182 0.287 0.949 0.497 0.038 0.056 0 0 1 0 -.039 0.441 0 0 0 0;0.532 -.14 0.1 0.105 -.087 -.032 1.099 0.01 -.338 0.146 0.246 0.963 0.497 0.043 0.056 0 0 1 0 0.016 0.346 0 0 0 0;0.54 -.15 0.096 0.107 -.086 -.035 1.099 0.022 -.336 0.109 0.204 0.974 0.497 0.044 0.056 0 0 1 0 0.016 0.346 0 0 0 0;0.539 -.158 0.122 -.114 0.026 0.658 1.1 0.028 -.335 0.071 0.195 0.981 0.498 0.044 0.056 0 0 1 0 0.016 0.346 0 0 0 0;0.523 -.175 0.171 -.137 -.047 0.514 1.11 0.062 -.201 0.038 0.22 0.996 0.498 0.045 0.056 0.25 1 1 -1 0 -1 0 0 0 0;0.511 -.184 0.194 -.138 -.028 0.241 1.106 0.049 0.013 0.027 0.243 1 0.497 0.054 0.056 0.25 1 1 -1 0 -1 0 0 0 0;0.507 -.164 0.208 -.136 0.034 0.187 1.102 0.04 0.039 0.029 0.265 1 0.494 0.075 0.056 0.25 1 1 -1 0 -1 0 0 0 0;0.502 -.141 0.222 -.137 0.067 0.177 1.1 0.053 0.034 0.031 0.286 1 0.491 0.097 0.056 0.25 1 1 1 0 1 0 0 0 0;0.49 -.137 0.236 -.137 0.081 0.169 1.099 0.036 0.028 0.032 0.304 1 0.49 0.098 0.056 0.25 1 1 1 0 1 0 0 0 0;0.474 -.146 0.249 -.135 0.079 0.159 1.1 0.007 0.024 0.033 0.322 1 0.492 0.086 0.056 0.25 1 1 1 0 1 0 0 0 0;0.46 -.149 0.261 -.132 0.09 0.148 1.098 -.022 0.021 0.034 0.338 1 0.493 0.081 0.056 0.25 1 1 -1 0 -1 0 0 0 0;0.452 -.133 0.273 -.134 0.098 0.135 1.098 -.011 0.02 0.034 0.352 1 0.491 0.094 0.056 0.25 1 1 -1 0 -1 0 0 0 0;0.445 -.107 0.284 -.138 0.118 0.122 1.097 0.011 0.019 0.034 0.365 1 0.486 0.119 0.056 0.25 1 1 -1 0 -1 0 0 0 0;0.436 -.086 0.293 -.14 0.119 0.107 1.095 0.034 0.019 0.034 0.377 1 0.481 0.138 0.056 0.25 1 1 1 0 1 0 0 0 0;0.423 -.082 0.301 -.139 0.12 0.093 1.095 0.019 0.019 0.034 0.387 1 0.48 0.138 0.056 0.25 1 1 1 0 1 0 0 0 0;0.408 -.088 0.308 -.135 0.105 0.079 1.094 -.005 0.018 0.034 0.396 1 0.483 0.13 0.056 0.25 1 1 0 0 0 0 1 1 0;0.394 -.091 0.297 -.155 0.097 -.141 1.11 -.028 0.172 0.054 0.403 1 0.484 0.126 0.053 0.25 1 1 0 0 0 0 1 1 0;0.378 -.092 0.284 -.177 0.091 -.168 1.127 -.043 0.182 0.075 0.409 1 0.483 0.127 0.051 0.25 0 1 0 0 0 0 1 1 0;0.36 -.092 0.268 -.185 0.094 -.197 1.132 -.064 0.192 0.098 0.413 1 0.482 0.132 0.048 0.25 0 0 0 1 0 1 1 0 1;0.347 -.094 0.245 -.187 0.101 -.201 1.133 -.084 0.172 0.121 0.416 1 0.48 0.141 0.048 0.25 0 0 -1 1 -1 0 0 0 0;0.335 -.09 0.22 -.196 0.104 -.194 1.138 -.09 0.135 0.143 0.417 0.999 0.474 0.158 0.046 0.25 0 1 -1 0 -1 0 0 1 0;0.322 -.084 0.197 -.203 0.105 -.186 1.142 -.087 0.101 0.163 0.417 0.998 0.466 0.182 0.043 0.25 0 1 0 0 0 0 0 1 1;0.308 -.076 0.175 -.21 0.104 -.18 1.145 -.079 0.069 0.181 0.416 0.996 0.452 0.214 0.04 0.25 0 1 -1 0 -1 0 0 1 0;0.293 -.065 0.155 -.217 0.102 -.174 1.148 -.064 0.04 0.198 0.413 0.995 0.43 0.255 0.037 0.25 0 1 0 0 0 0 0 1 1;0.276 -.055 0.137 -.223 0.1 -.17 1.149 -.049 0.012 0.213 0.408 0.993 0.397 0.304 0.035 0.25 0 1 0 0 0 0 0 1 1;0.259 -.045 0.119 -.229 0.098 -.166 1.149 -.039 -.013 0.227 0.403 0.991 0.348 0.359 0.032 0.25 0 1 1 0 1 0 0 1 0;0.28 -.035 0.102 0.234 0.032 -.099 1.121 -.013 -.065 0.238 0.406 0.989 0.267 0.423 0.031 0.25 0 0 0 -1 0 -1 0 0 0;0.302 -.023 0.088 0.228 0.033 -.106 1.119 0.007 -.102 0.248 0.409 0.988 0.149 0.477 0.031 0.25 0 1 0 0 0 0 0 0 0;0.322 -.011 0.074 0.223 0.032 -.111 1.115 0.022 -.132 0.256 0.41 0.985 0.001 0.5 0.031 0.25 0 0 0 -1 0 -1 0 0 0;0.341 0.003 0.063 0.22 0.029 -.114 1.111 0.036 -.154 0.263 0.41 0.981 -.15 0.477 0.031 0.25 0 0 -1 0 -1 0 0 0 0;0.359 0.02 0.05 0.216 0.028 -.117 1.107 0.059 -.175 0.269 0.408 0.972 -.275 0.417 0.031 0.25 0 0 -1 0 -1 -1 0 0 0;0.376 0.042 0.035 0.213 0.026 -.121 1.101 0.085 -.199 0.273 0.405 0.953 -.364 0.342 0.031 0.25 0 0 -1 0 -1 0 0 0 0;0.391 0.065 0.019 0.209 0.027 -.123 1.093 0.119 -.222 0.276 0.401 0.93 -.422 0.267 0.031 0.25 0 0 0 -1 0 0 0 0 0
-.009 0.327 0.127 -.377 -.199 0.01 0.754 -.039 0.013 0.034 0.187 1 -.494 0.075 0.041 0.25 1 0 1 0 1 1 0 0 0;-.021 0.309 0.127 -.377 -.237 -.005 0.741 -.04 0.013 0.034 0.187 1 -.489 0.104 0.041 0.25 1 0 1 0 1 1 0 0 0;-.033 0.289 0.127 -.38 -.275 -.019 0.728 -.04 0.012 0.034 0.187 1 -.482 0.134 0.041 0.25 1 0 1 0 1 1 0 0 0;-.05 0.267 0.126 -.393 -.291 -.004 0.716 -.047 0.012 0.034 0.187 1 -.474 0.158 0.041 0.25 1 0 0 0 0 0 0 0 0;-.074 0.243 0.125 -.391 -.317 -.018 0.706 -.041 0.012 0.034 0.186 1 -.47 0.17 0.041 0.25 1 0 0 0 0 0 0 0 0;-.103 0.217 0.125 -.393 -.337 -.01 0.697 -.03 0.012 0.034 0.186 1 -.468 0.176 0.041 0.25 1 0 0 0 0 0 0 0 0;-.123 0.205 0.133 -.355 0.13 0.159 0.674 -.058 -.005 0.034 0.192 1 -.464 0.187 0.041 0.25 1 0 -1 0 -1 0 0 0 1;-.151 0.216 0.145 -.351 0.122 0.14 0.672 -.054 -.003 0.034 0.207 1 -.463 0.188 0.041 0.25 1 0 -1 0 -1 0 0 0 1;-.187 0.221 0.155 -.354 0.112 0.126 0.671 -.036 -.001 0.034 0.22 1 -.469 0.172 0.041 0.25 1 0 -1 0 -1 0 0 0 1;-.228 0.22 0.163 -.328 0.105 0.11 0.648 -.012 0.004 0.034 0.232 1 -.478 0.148 0.041 0.25 1 -1 -1 0 -1 0 0 0 0;-.265 0.215 0.17 -.27 0.108 0.094 0.6 0.009 0.007 0.034 0.242 1 -.486 0.119 0.041 0.25 1 -1 -1 0 -1 0 0 0 0;-.298 0.208 0.176 -.21 0.124 0.079 0.547 0.021 0.009 0.034 0.251 1 -.492 0.087 0.041 0.25 1 -1 -1 0 -1 0 0 0 0;-.322 0.204 0.181 -.143 0.123 0.065 0.492 0.04 0.009 0.034 0.258 1 -.496 0.063 0.041 0.25 1 -1 1 0 1 0 0 0 0;-.332 0.212 0.186 -.071 0.127 0.051 0.436 0.04 0.008 0.034 0.264 1 -.497 0.058 0.041 0.25 1 -1 1 0 1 0 0 0 0;-.33 0.229 0.19 0.007 0.13 0.038 0.38 0.03 0.007 0.034 0.269 1 -.496 0.066 0.041 0.25 1 -1 1 0 1 0 0 0 0;-.318 0.251 0.192 0.042 0.121 0.025 0.358 0.022 0.006 0.034 0.271 1 -.493 0.083 0.041 0.25 1 0 1 -1 1 0 0 0 0;-.3 0.276 0.194 0.062 0.102 0.011 0.348 0.016 0.006 0.034 0.273 1 -.488 0.108 0.041 0.25 1 0 1 -1 1 0 0 0 0;-.276 0.301 0.194 0.075 0.076 -.003 0.343 0.011 0.006 0.034 0.273 1 -.481 0.137 0.041 0.25 1 1 1 0 1 0 0 0 1;-.249 0.324 0.194 0.064 0.046 -.018 0.355 0.006 0.006 0.034 0.272 1 -.471 0.169 0.041 0.25 1 1 1 0 1 0 0 0 1;-.219 0.343 0.192 0.053 0.015 -.033 0.365 -.002 0.006 0.034 0.269 1 -.457 0.202 0.041 0.25 1 1 1 0 1 0 0 0 1;-.186 0.359 0.189 0.053 -.014 -.047 0.364 -.012 0.006 0.034 0.265 1 -.44 0.237 0.041 0.25 1 0 1 0 1 1 0 0 0;-.152 0.37 0.185 0.063 -.049 -.061 0.353 -.018 0.006 0.034 0.259 1 -.421 0.27 0.041 0.25 1 0 1 0 1 1 0 0 0;-.117 0.374 0.179 0.072 -.088 -.075 0.341 -.02 0.006 0.034 0.252 1 -.399 0.301 0.041 0.25 1 0 1 0 1 1 0 0 0;-.081 0.372 0.173 0.07 -.131 -.09 0.334 -.018 0.006 0.034 0.243 1 -.376 0.33 0.071 0.25 1 1 1 0 1 0 0 0 0;-.047 0.364 0.165 0.044 -.177 -.105 0.343 -.015 0.006 0.034 0.233 1 -.35 0.357 0.071 0.25 1 1 1 0 1 0 0 0 0;-.015 0.349 0.156 0.013 -.221 -.119 0.352 -.012 0.006 0.034 0.222 1 -.321 0.383 0.071 0.25 1 1 1 0 1 0 0 0 0;0.013 0.328 0.146 -.023 -.263 -.134 0.363 -.01 0.006 0.034 0.209 1 -.29 0.407 0.071 0.25 1 1 1 0 1 0 0 0 0;0.036 0.302 0.134 -.061 -.302 -.149 0.373 -.009 0.006 0.034 0.195 1 -.258 0.429 0.071 0.25 1 1 1 0 1 0 0 0 0;0.051 0.272 0.127 -.192 -.306 0.092 0.383 -.008 0.006 0.034 0.185 1 -.224 0.447 0.071 0.25 1 1 1 0 1 0 0 0 0;0.055 0.24 0.134 -.233 -.331 0.077 0.393 -.009 0.007 0.034 0.194 1 -.189 0.463 0.071 0.25 1 1 1 0 1 0 0 0 0;0.052 0.206 0.14 -.276 -.353 0.062 0.402 -.01 0.007 0.034 0.201 1 -.153 0.476 0.071 0.25 1 1 1 0 1 0 0 0 0;0.045 0.199 0.157 -.206 0.142 0.261 0.406 -.025 0.004 0.033 0.221 1 -.123 0.485 0.071 0.25 1 1 1 0 1 0 0 0 0;0.044 0.205 0.178 -.193 0.104 0.238 0.402 -.016 0.01 0.033 0.246 1 -.092 0.491 0.071 0.25 1 0 1 0 1 -1 0 0 0;0.044 0.208 0.197 -.171 0.072 0.223 0.389 -.011 0.01 0.033 0.269 1 -.059 0.496 0.071 0.25 1 0 1 0 1 -1 0 0 0;0.047 0.209 0.216 -.15 0.042 0.21 0.376 -.009 0.009 0.034 0.292 1 -.026 0.499 0.071 0.25 1 0 1 0 1 -1 0 0 0;0.046 0.21 0.233 -.128 0.05 0.197 0.361 -.028 0.007 0.034 0.312 1 -.005 0.5 0.071 0.25 1 0 -1 0 -1 -1 0 0 0;0.035 0.214 0.248 -.111 0.055 0.183 0.347 -.032 0.007 0.034 0.331 1 -.01 0.5 0.071 0.25 1 0 -1 0 -1 -1 0 0 0;0.02 0.22 0.263 -.097 0.059 0.17 0.336 -.026 0.006 0.034 0.349 1 -.029 0.499 0.071 0.25 1 0 -1 0 -1 -1 0 0 0;0.004 0.225 0.276 -.086 0.047 0.155 0.328 -.007 0.006 0.034 0.365 1 -.051 0.497 0.071 0.25 1 0 0 0 0 1 0 0 0;-.006 0.229 0.288 -.075 0.043 0.141 0.319 0.001 0.005 0.034 0.38 1 -.063 0.496 0.071 0.25 1 0 0 0 0 1 0 0 0;-.014 0.233 0.299 -.064 0.044 0.127 0.31 0.003 0.005 0.034 0.393 1 -.071 0.495 0.071 0.25 1 0 0 0 0 1 0 0 0;-.018 0.236 0.309 -.071 0.025 0.112 0.315 0.015 0.005 0.034 0.405 1 -.07 0.495 0.071 0.25 1 1 1 0 1 0 0 0 0;-.015 0.237 0.318 -.086 0.007 0.097 0.328 0.018 0.006 0.034 0.416 1 -.054 0.497 0.071 0.25 1 1 1 0 1 0 0 0 0;-.01 0.237 0.325 -.087 -.008 0.083 0.329 0.014 0.006 0.034 0.425 1 -.029 0.499 0.071 0.25 1 0 1 0 1 -1 0 0 0;-.001 0.236 0.332 -.073 -.024 0.068 0.319 0.01 0.005 0.034 0.432 1 -.001 0.5 0.071 0.25 1 0 1 0 1 -1 0 0 0;0.009 0.232 0.337 -.06 -.044 0.054 0.308 0.007 0.005 0.034 0.438 1 0.028 0.499 0.071 0.25 1 0 1 0 1 -1 0 0 0;0.019 0.226 0.337 -.053 -.057 -.157 0.3 0.001 0.153 0.039 0.443 1 0.057 0.497 0.071 0.25 1 0 0 0 0 1 1 0 1;0.024 0.22 0.323 -.056 -.056 -.183 0.3 -.011 0.161 0.059 0.446 1 0.076 0.494 0.071 0.25 1 0 0 0 0 1 1 0 1;0.027 0.212 0.308 -.058 -.054 -.212 0.3 -.022 0.172 0.081 0.448 1 0.09 0.492 0.071 0.25 0 0 0 0 0 1 1 0 1;0.029 0.193 0.298 -.06 -.041 -.247 0.299 -.04 0.183 0.104 0.448 0.998 0.102 0.489 0.071 0.25 0 0 -1 1 -1 1 0 0 0;0.031 0.167 0.291 -.064 -.02 -.248 0.3 -.06 0.165 0.128 0.447 0.991 0.112 0.483 0.071 0.25 0 0 0 0 0 1 1 0 1;0.032 0.066 0.288 -.076 -.345 -.392 0.307 0.192 0.242 0.149 0.444 0.934 0.119 0.454 0.071 0 0 0 1 1 1 1 0 0 0;0.026 -.03 0.256 -.08 -.233 -.467 0.309 0.127 0.273 0.169 0.44 0.812 0.121 0.394 0.071 0 0 0 1 0 1 0 0 0 0;0.019 -.101 0.199 -.082 -.11 -.509 0.31 0.062 0.288 0.188 0.434 0.643 0.122 0.311 0.071 0 0 0 1 0 1 0 0 0 0;0.005 -.153 0.2 -.075 -.247 0.286 0.307 0.035 0.245 0.199 0.48 0.512 0.114 0.246 0.071 0 0 1 0 0 0 0 0 0 1;-.006 -.225 0.175 -.086 -.365 0.232 0.308 0.024 0.234 0.207 0.526 0.285 0.109 0.134 0.071 0 0 1 0 1 -1 -1 1 1 0;-.015 -.296 0.129 -.111 -.434 0.14 0.326 -.002 0.232 0.208 0.571 0.052 0.104 0.02 0.068 0 0 1 0 1 -1 -1 1 1 0;-.023 -.355 0.059 -.131 -.447 0.035 0.344 -.05 0.227 0.207 0.614 -.184 0.101 -.094 0.066 0 0 1 0 1 -1 -1 1 1 0;-.031 -.396 -.032 -.15 -.431 -.065 0.362 -.098 0.209 0.206 0.656 -.41 0.1 -.204 0.063 0 0 1 0 1 -1 -1 1 1 0;-.04 -.41 -.138 -.169 -.392 -.156 0.381 -.141 0.181 0.205 0.697 -.613 0.099 -.302 0.06 0 0 1 0 -1 -1 -1 1 1 0;-.051 -.395 -.25 -.188 -.337 -.232 0.4 -.175 0.143 0.204 0.735 -.782 0.099 -.384 0.057 0 0 1 0 -1 -1 -1 1 1 0;-.063 -.349 -.361 -.209 -.268 -.292 0.42 -.2 0.098 0.203 0.773 -.906 0.1 -.444 0.055 0 0 1 0 -1 -1 -1 1 1 0;-.078 -.271 -.461 -.23 -.191 -.332 0.44 -.212 0.048 0.202 0.809 -.98 0.101 -.48 0.052 0 0 1 0 -1 -1 -1 1 1 0;-.096 -.165 -.542 -.252 -.11 -.353 0.46 -.213 -.003 0.201 0.843 -.999 0.102 -.489 0.049 0 0 1 0 -1 -1 -1 1 1 0;-.117 -.036 -.595 -.275 -.031 -.355 0.48 -.201 -.052 0.2 0.876 -.962 0.103 -.471 0.046 0 0 1 0 -1 -1 -1 1 1 0;-.142 0.108 -.616 -.299 0.044 -.339 0.499 -.179 -.097 0.199 0.908 -.871 0.102 -.426 0.043 0 0 1 0 -1 0 -1 1 1 0;-.169 0.259 -.599 -.323 0.111 -.309 0.518 -.149 -.136 0.198 0.938 -.731 0.099 -.358 0.041 0 0 1 0 -1 1 -1 1 0 0;-.194 0.408 -.544 -.324 0.17 -.265 0.518 -.114 -.168 0.197 0.967 -.55 0.092 -.27 0.041 0 0 1 0 -1 1 -1 1 0 0;-.217 0.551 -.442 -.324 0.22 -.208 0.519 -.073 -.192 0.196 0.994 -.323 0.085 -.159 0.041 0 0 1 0 -1 1 1 0 0 0;-.239 0.669 -.298 -.324 0.254 -.143 0.519 -.026 -.205 0.195 1.019 -.07 0.079 -.035 0.041 0 0 1 0 -1 1 1 0 0 0;-.26 0.746 -.136 -.324 0.273 -.08 0.52 0.017 -.206 0.194 1.043 0.17 0.074 0.083 0.041 0 0 1 0 -1 1 1 0 0 0;-.276 0.786 0.003 -.322 0.287 -.027 0.522 0.037 -.204 0.191 1.066 0.349 0.07 0.171 0.041 0 0 1 0 -1 1 1 0 0 0;-.284 0.803 0.15 -.317 0.294 0.027 0.523 0.052 -.2 0.188 1.087 0.516 0.069 0.253 0.041 0 0 1 0 1 1 1 0 0 0;-.285 0.794 0.303 -.309 0.293 0.081 0.526 0.064 -.196 0.182 1.107 0.664 0.073 0.325 0.041 0 0 1 0 1 1 1 0 0 0;-.28 0.76 0.454 -.3 0.285 0.135 0.528 0.072 -.191 0.176 1.125 0.788 0.081 0.386 0.041 0 0 1 0 1 1 1 0 0 0;-.272 0.7 0.601 -.289 0.269 0.185 0.532 0.076 -.187 0.168 1.142 0.884 0.094 0.432 0.041 0 0 1 0 1 1 1 0 0 0;-.262 0.614 0.737 -.278 0.245 0.232 0.535 0.078 -.183 0.158 1.158 0.95 0.111 0.463 0.041 0 0 1 0 1 1 1 0 0 0;-.253 0.505 0.859 -.267 0.215 0.273 0.539 0.078 -.179 0.147 1.172 0.983 0.132 0.478 0.041 0 0 1 0 1 1 1 0 0 0;-.247 0.402 0.95 -.256 0.188 0.303 0.543 0.071 -.178 0.135 1.184 0.986 0.156 0.475 0.041 0 0 1 0 1 1 -1 0 0 0;-.24 0.32 1.019 -.245 0.169 0.324 0.547 0.054 -.182 0.121 1.195 0.971 0.184 0.461 0.041 0 0 1 0 1 1 1 0 0 0;-.226 0.205 1.086 -.23 0.142 0.349 0.548 0.038 -.193 0.106 1.205 0.933 0.216 0.434 0.041 0 0 1 0 1 1 1 0 0 0;-.203 0.092 1.141 -.212 0.115 0.371 0.545 0.021 -.213 0.09 1.213 0.88 0.25 0.398 0.041 0 0 1 0 1 -1 -1 0 0 0;-.195 0.044 1.179 -.202 0.109 0.357 0.544 -.003 -.214 0.073 1.219 0.847 0.277 0.369 0.041 0 0 1 0 1 -1 -1 1 0 0;-.239 0.127 1.194 -.208 0.171 0.273 0.551 -.071 -.152 0.061 1.224 0.872 0.294 0.359 0.041 0 0 1 0 1 -1 -1 1 0 0;-.282 0.334 1.171 -.208 0.211 0.205 0.551 -.112 -.105 0.051 1.228 0.935 0.303 0.371 0.041 0 0 1 0 1 -1 -1 1 0 0;-.285 0.571 1.102 -.181 0.219 0.145 0.533 -.121 -.079 0.042 1.23 0.984 0.311 0.384 0.041 0 1 -1 1 0 1 0 0 0 0;-.264 0.724 1.036 -.087 0.171 0.068 0.464 -.096 -.039 0.035 1.231 0.998 0.322 0.382 0.041 0.25 1 -1 1 0 1 0 0 0 0;-.226 0.799 1 0.005 0.102 0.005 0.395 -.063 -.006 0.032 1.231 1 0.336 0.371 0.041 0.25 1 -1 1 0 1 0 0 0 0;-.18 0.817 0.996 0.094 0.038 -.03 0.329 -.034 0.009 0.032 1.229 1 0.351 0.356 0.041 0.25 1 -1 1 0 1 0 0 0 0;-.128 0.825 0.992 0.162 -.012 -.044 0.277 -.016 0.009 0.033 1.225 1 0.366 0.341 0.041 0.25 1 0 1 -1 1 0 0 0 0;-.07 0.827 0.988 0.177 -.057 -.056 0.263 -.003 0.008 0.033 1.22 1 0.382 0.323 0.041 0.25 1 0 1 -1 1 0 0 0 0;-.007 0.821 0.984 0.189 -.096 -.069 0.251 0.003 0.006 0.034 1.214 1 0.399 0.302 0.041 0.25 1 0 1 -1 1 0 0 0 0;0.057 0.809 0.978 0.197 -.131 -.082 0.24 0.006 0.005 0.034 1.206 1 0.415 0.279 0.041 0.25 1 0 1 -1 1 0 0 0 0;0.123 0.79 0.971 0.176 -.167 -.096 0.249 0.01 0.005 0.034 1.197 1 0.431 0.254 0.041 0.25 1 1 1 0 1 0 0 0 0;0.188 0.763 0.963 0.143 -.202 -.11 0.265 0.011 0.005 0.034 1.186 1 0.446 0.226 0.041 0.25 1 1 1 0 1 0 0 0 0;0.252 0.728 0.954 0.107 -.236 -.125 0.281 0.01 0.005 0.034 1.174 1 0.46 0.195 0.041 0.25 1 1 1 0 1 0 0 0 0;0.311 0.684 0.944 0.069 -.268 -.14 0.296 0.009 0.005 0.034 1.161 1 0.473 0.161 0.041 0.25 1 1 1 0 1 0 0 0 0;0.365 0.633 0.932 0.028 -.3 -.155 0.311 0.007 0.005 0.034 1.146 1 0.484 0.126 0.041 0.25 1 1 1 0 1 0 0 0 0;0.413 0.575 0.919 -.014 -.33 -.17 0.324 0.005 0.005 0.034 1.129 1 0.492 0.089 0.041 0.25 1 1 1 0 1 0 0 0 0;0.449 0.514 0.897 -.048 -.342 -.384 0.331 -.008 0.155 0.044 1.111 1 0.497 0.054 0.041 0.25 1 0 0 1 0 0 1 0 1;0.467 0.463 0.864 -.064 -.344 -.41 0.331 -.019 0.163 0.065 1.092 1 0.499 0.031 0.041 0.25 1 0 0 1 0 0 1 0 1;0.483 0.415 0.827 -.081 -.34 -.44 0.331 -.033 0.174 0.087 1.071 1 0.5 0.012 0.041 0.25 0 0 0 1 0 0 1 0 1;0.505 0.367 0.779 -.102 -.336 -.471 0.333 -.045 0.181 0.111 1.049 1 0.5 -.006 0.041 0.25 0 1 0 1 0 0 1 1 1;0.53 0.322 0.723 -.153 -.331 -.475 0.354 -.056 0.165 0.135 1.026 0.999 0.499 -.022 0.038 0.25 0 1 -1 1 -1 0 0 1 0;0.555 0.281 0.659 -.207 -.326 -.466 0.377 -.066 0.137 0.158 1.001 0.996 0.497 -.034 0.035 0.25 0 1 0 1 0 0 0 1 0;0.578 0.242 0.586 -.265 -.32 -.452 0.399 -.073 0.102 0.18 0.975 0.989 0.493 -.043 0.032 0.25 0 1 -1 1 -1 0 0 1 0;0.593 0.207 0.51 -.322 -.316 -.432 0.419 -.079 0.064 0.2 0.947 0.977 0.486 -.049 0.03 0.25 0 1 0 0 0 0 0 1 0;0.594 0.173 0.439 -.376 -.31 -.41 0.436 -.084 0.027 0.22 0.918 0.962 0.478 -.055 0.027 0.25 0 1 0 0 0 0 0 1 0;0.585 0.141 0.374 -.425 -.305 -.388 0.45 -.089 -.007 0.239 0.887 0.946 0.469 -.06 0.024 0.25 0 1 0 0 0 0 0 1 0;0.566 0.111 0.314 -.47 -.301 -.365 0.462 -.093 -.041 0.257 0.855 0.929 0.46 -.063 0.021 0.25 0 1 -1 0 -1 0 0 1 0;0.538 0.085 0.259 -.51 -.3 -.342 0.473 -.093 -.072 0.275 0.822 0.911 0.451 -.063 0.018 0.25 0 1 0 0 0 0 0 1 0;0.503 0.061 0.21 -.546 -.301 -.32 0.482 -.092 -.101 0.292 0.787 0.893 0.443 -.061 0.016 0.25 0 1 -1 0 -1 0 0 1 0;0.462 0.043 0.166 -.579 -.31 -.294 0.491 -.089 -.128 0.309 0.75 0.876 0.435 -.061 0.013 0.25 0 1 0 0 0 -1 0 1 0;0.395 0.059 0.155 -.803 -.013 -.203 0.667 -.354 -.159 0.326 0.713 0.884 0.443 -.084 0.01 0 0 1 0 -1 0 -1 1 1 1;0.311 0.091 0.157 -.783 -.067 -.28 0.679 -.369 -.024 0.341 0.674 0.887 0.463 -.113 0.009 0 0 0 -1 1 -1 1 0 0 0;0.231 0.114 0.138 -.749 -.134 -.339 0.672 -.361 0.115 0.356 0.633 0.839 0.476 -.131 0.009 0 0 -1 1 0 1 0 0 0 1;0.228 0.159 0.168 0.335 0.317 0.091 0.569 -.382 0.233 0.359 0.667 0.792 0.48 -.138 0.009 0 0 -1 0 0 0 0 0 0 1;0.226 0.216 0.181 0.321 0.338 0.095 0.513 -.342 0.376 0.362 0.7 0.686 0.467 -.123 0.009 0 0 -1 0 0 0 0 0 0 1;0.222 0.279 0.182 0.305 0.358 0.086 0.441 -.273 0.502 0.361 0.731 0.536 0.44 -.087 0.009 0 0 0 -1 0 -1 0 0 0 0;0.217 0.342 0.167 0.293 0.363 0.064 0.35 -.172 0.607 0.36 0.761 0.352 0.401 -.036 0.009 0 0 -1 0 0 0 0 0 0 0;0.215 0.4 0.139 0.287 0.36 0.041 0.244 -.055 0.676 0.36 0.79 0.147 0.351 0.026 0.009 0 0 -1 0 0 0 0 0 0 0;0.219 0.452 0.1 0.286 0.352 0.021 0.129 0.071 0.706 0.359 0.817 -.067 0.295 0.096 0.009 0 0 -1 0 0 0 0 0 0 0;0.232 0.493 0.051 0.289 0.339 0.007 0.014 0.199 0.693 0.357 0.843 -.277 0.235 0.169 0.009 0 0 -1 1 0 1 0 0 0 1;0.257 0.524 -.002 0.294 0.324 -.002 -.094 0.321 0.639 0.356 0.867 -.469 0.176 0.241 0.009 0 0 0 1 0 1 0 0 0 0;0.291 0.542 -.054 0.3 0.308 -.003 -.188 0.43 0.547 0.355 0.889 -.633 0.122 0.31 0.009 0 0 -1 1 0 1 0 0 0 1;0.334 0.55 -.103 0.304 0.293 0.001 -.264 0.521 0.423 0.354 0.911 -.758 0.076 0.372 0.009 0 0 -1 1 0 1 0 0 0 1;0.386 0.547 -.144 0.304 0.282 0.009 -.316 0.588 0.274 0.353 0.93 -.837 0.04 0.423 0.009 0 0 0 1 -1 1 0 0 0 0;0.442 0.537 -.174 0.302 0.274 0.02 -.342 0.626 0.109 0.352 0.949 -.864 0.016 0.463 0.009 0 0 -1 1 0 1 0 0 0 1;0.502 0.521 -.191 0.294 0.271 0.032 -.339 0.634 -.063 0.351 0.965 -.839 0.005 0.488 0.009 0 0 0 1 -1 1 0 0 0 0;0.563 0.503 -.194 0.282 0.272 0.042 -.309 0.61 -.23 0.35 0.981 -.763 0.007 0.499 0.009 0 0 0 1 -1 1 0 0 0 0;0.622 0.486 -.183 0.268 0.277 0.047 -.253 0.557 -.383 0.349 0.995 -.64 0.022 0.496 0.009 0 0 0 1 -1 1 0 0 0 0;0.676 0.471 -.16 0.251 0.285 0.047 -.174 0.477 -.512 0.348 1.007 -.478 0.049 0.48 0.009 0 0 0 1 -1 1 0 0 0 0;0.725 0.462 -.127 0.235 0.293 0.041 -.078 0.376 -.611 0.347 1.018 -.286 0.086 0.452 0.009 0 0 -1 1 0 1 0 0 0 0;0.764 0.462 -.095 0.236 0.294 0.032 -.012 0.302 -.656 0.345 1.027 -.141 0.121 0.429 0.009 0 0 -1 1 0 1 0 0 0 0;0.803 0.46 -.059 0.24 0.29 0.028 0.054 0.235 -.681 0.341 1.035 -.006 0.158 0.406 0.009 0 0 0 1 -1 1 0 0 0 0;0.842 0.452 -.019 0.247 0.284 0.026 0.116 0.175 -.692 0.336 1.042 0.115 0.198 0.384 0.009 0 0 0 1 -1 1 0 0 0 0;0.883 0.437 0.023 0.257 0.274 0.027 0.173 0.12 -.693 0.33 1.047 0.223 0.237 0.364 0.009 0 0 0 1 -1 1 0 0 0 0;0.924 0.413 0.069 0.269 0.261 0.032 0.222 0.07 -.686 0.322 1.051 0.318 0.275 0.343 0.009 0 0 0 1 -1 1 0 0 0 0;0.966 0.379 0.117 0.282 0.245 0.038 0.265 0.022 -.675 0.312 1.053 0.401 0.313 0.322 0.009 0 0 0 1 -1 1 0 0 0 0;1.008 0.331 0.168 0.296 0.225 0.047 0.3 -.025 -.662 0.301 1.054 0.472 0.348 0.298 0.009 0 0 0 1 -1 1 0 0 0 0;1.047 0.269 0.22 0.311 0.202 0.057 0.326 -.071 -.647 0.289 1.053 0.532 0.382 0.272 0.009 0 0 0 1 -1 1 0 0 0 0;1.082 0.193 0.274 0.324 0.174 0.068 0.345 -.118 -.632 0.275 1.051 0.583 0.412 0.242 0.009 0 0 0 0 0 0 0 0 0 0;1.109 0.116 0.328 0.334 0.146 0.08 0.357 -.161 -.618 0.26 1.048 0.625 0.437 0.214 0.009 0 0 0 0 0 0 0 0 0 0;1.129 0.04 0.382 0.341 0.119 0.092 0.363 -.2 -.605 0.244 1.043 0.659 0.455 0.189 0.009 0 0 0 0 0 0 0 0 0 0;1.141 -.034 0.436 0.345 0.094 0.105 0.366 -.234 -.593 0.225 1.036 0.687 0.469 0.166 0.009 0 0 0 0 0 0 0 0 0 0;1.148 -.105 0.487 0.346 0.071 0.116 0.365 -.265 -.583 0.206 1.028 0.708 0.477 0.148 0.009 0 0 0 0 0 0 0 0 0 0;1.151 -.173 0.537 0.345 0.048 0.127 0.363 -.291 -.575 0.185 1.019 0.724 0.482 0.132 0.009 0 0 0 0 0 0 0 0 0 0;1.149 -.238 0.584 0.343 0.028 0.138 0.358 -.315 -.569 0.162 1.008 0.737 0.483 0.121 0.009 0 0 0 0 0 0 0 0 0 0;1.145 -.301 0.63 0.34 0.009 0.147 0.353 -.336 -.564 0.139 0.996 0.746 0.482 0.112 0.009 0 0 0 0 0 0 0 0 0 0;1.138 -.361 0.674 0.335 -.009 0.156 0.346 -.354 -.56 0.113 0.983 0.752 0.477 0.106 0.009 0 0 0 0 0 0 0 0 0 0
1.971 -2.587 2.955 -1.921 -.047 0.075 1.047 0 0.018 0.034 3.54 1 -.454 -.208 0.171 0.25 1 1 0 0 0 1 0 1 0;1.81 -2.591 2.961 -1.942 -.047 0.06 1.064 0 0.018 0.034 3.55 1 -.455 -.207 0.168 0.25 1 1 0 0 0 1 0 1 0;1.647 -2.594 2.965 -1.963 -.047 0.045 1.08 0 0.018 0.034 3.558 1 -.456 -.205 0.165 0.25 1 1 0 0 0 1 0 1 0;1.515 -2.579 2.968 -1.966 -.051 0.031 1.083 -.002 0.018 0.034 3.565 1 -.454 -.209 0.195 0.25 1 0 -1 0 -1 0 0 0 1;1.449 -2.526 2.971 -1.961 -.094 0.016 1.082 0.016 0.018 0.034 3.571 1 -.447 -.225 0.195 0.25 1 0 -1 0 -1 0 0 0 1;1.425 -2.454 2.974 -1.951 -.162 0.002 1.078 0.045 0.018 0.034 3.575 1 -.434 -.247 0.195 0.25 1 0 -1 0 -1 0 0 0 1;1.403 -2.385 2.976 -1.931 -.239 -.012 1.069 0.081 0.018 0.034 3.577 1 -.42 -.27 0.195 0.25 1 0 0 0 0 0 0 0 0;1.344 -2.345 2.977 -1.91 -.274 -.026 1.058 0.091 0.018 0.034 3.579 1 -.41 -.287 0.195 0.25 1 0 0 0 0 0 0 0 0;1.26 -2.324 2.975 -1.891 -.282 -.04 1.048 0.085 0.018 0.034 3.578 1 -.402 -.298 0.195 0.25 1 0 0 0 0 0 0 0 0;1.185 -2.302 2.972 -1.875 -.283 -.055 1.042 0.073 0.018 0.034 3.576 1 -.392 -.31 0.195 0.25 1 0 -1 0 -1 0 0 0 1;1.154 -2.261 2.969 -1.854 -.327 -.069 1.035 0.087 0.017 0.034 3.573 1 -.376 -.329 0.195 0.25 1 0 -1 0 -1 0 0 0 1;1.153 -2.209 2.965 -1.825 -.403 -.083 1.025 0.12 0.017 0.034 3.569 1 -.355 -.352 0.195 0.25 1 0 -1 0 -1 0 0 0 1;1.171 -2.152 2.96 -1.787 -.506 -.096 1.012 0.171 0.017 0.034 3.563 1 -.328 -.377 0.195 0.25 1 0 -1 1 -1 -1 0 0 0;1.201 -2.096 2.954 -1.729 -.611 -.11 0.988 0.224 0.017 0.034 3.555 1 -.298 -.402 0.195 0.25 1 0 -1 1 -1 -1 0 0 0;1.244 -2.037 2.948 -1.658 -.701 -.123 0.957 0.265 0.016 0.034 3.546 1 -.263 -.425 0.195 0.25 1 0 -1 1 -1 -1 0 0 0;1.301 -1.971 2.94 -1.574 -.776 -.136 0.92 0.295 0.016 0.034 3.536 1 -.224 -.447 0.195 0.25 1 0 -1 1 -1 -1 0 0 0;1.371 -1.896 2.931 -1.476 -.832 -.149 0.878 0.313 0.015 0.034 3.524 1 -.179 -.467 0.195 0.25 1 0 -1 1 -1 -1 0 0 0;1.451 -1.81 2.922 -1.369 -.869 -.161 0.833 0.318 0.014 0.034 3.511 1 -.131 -.483 0.195 0.25 1 0 -1 1 -1 -1 0 0 0;1.538 -1.709 2.911 -1.256 -.887 -.174 0.787 0.312 0.013 0.034 3.496 1 -.079 -.494 0.195 0.25 1 1 -1 0 -1 0 0 0 0;1.629 -1.593 2.899 -1.145 -.887 -.186 0.746 0.296 0.013 0.034 3.48 1 -.024 -.499 0.195 0.25 1 1 -1 0 -1 0 0 0 0;1.719 -1.462 2.886 -1.033 -.87 -.198 0.706 0.273 0.012 0.034 3.462 1 0.032 -.499 0.195 0.25 1 1 -1 0 -1 0 0 0 0;1.802 -1.317 2.871 -.932 -.839 -.211 0.676 0.245 0.011 0.034 3.443 1 0.088 -.492 0.194 0.25 1 1 -1 0 -1 -1 0 1 0;1.874 -1.161 2.856 -.854 -.799 -.223 0.663 0.214 0.011 0.034 3.423 1 0.143 -.479 0.191 0.25 1 1 -1 0 -1 -1 0 1 0;1.931 -.998 2.838 -.783 -.751 -.236 0.655 0.184 0.011 0.034 3.401 1 0.195 -.46 0.188 0.25 1 1 -1 0 -1 -1 0 1 0;1.97 -.833 2.82 -.723 -.699 -.25 0.651 0.155 0.011 0.034 3.378 1 0.243 -.437 0.186 0.25 1 1 -1 0 -1 1 0 1 0;1.992 -.671 2.8 -.673 -.645 -.263 0.653 0.128 0.011 0.034 3.353 1 0.287 -.41 0.183 0.25 1 1 -1 0 -1 1 0 1 0;1.997 -.516 2.778 -.634 -.591 -.277 0.658 0.104 0.011 0.034 3.327 1 0.325 -.38 0.18 0.25 1 1 -1 0 -1 0 0 0 0;1.988 -.371 2.755 -.582 -.542 -.29 0.65 0.086 0.011 0.034 3.299 1 0.357 -.35 0.18 0.25 1 1 -1 0 -1 0 0 0 0;1.968 -.232 2.73 -.538 -.497 -.304 0.645 0.072 0.011 0.034 3.271 1 0.386 -.318 0.18 0.25 1 1 -1 0 -1 0 0 0 0;1.939 -.099 2.705 -.5 -.455 -.317 0.641 0.063 0.011 0.034 3.24 1 0.411 -.285 0.18 0.25 1 1 -1 0 -1 0 0 0 0;1.902 0.03 2.677 -.466 -.415 -.331 0.638 0.056 0.011 0.034 3.208 1 0.433 -.251 0.18 0.25 1 1 -1 0 -1 0 0 0 0;1.857 0.156 2.649 -.437 -.376 -.344 0.636 0.051 0.011 0.034 3.175 1 0.451 -.215 0.18 0.25 1 1 -1 0 -1 0 0 0 0;1.804 0.279 2.619 -.411 -.338 -.358 0.634 0.048 0.011 0.034 3.141 1 0.467 -.179 0.18 0.25 1 1 -1 0 -1 0 0 0 0;1.744 0.399 2.588 -.389 -.299 -.372 0.633 0.046 0.011 0.034 3.105 1 0.479 -.142 0.18 0.25 1 1 -1 0 -1 0 0 0 0;1.675 0.516 2.556 -.37 -.26 -.385 0.631 0.044 0.011 0.034 3.067 1 0.489 -.104 0.18 0.25 1 1 -1 0 -1 0 0 0 0;1.6 0.63 2.522 -.355 -.221 -.399 0.631 0.043 0.011 0.034 3.029 1 0.496 -.065 0.18 0.25 1 1 1 0 1 0 0 0 0;1.548 0.668 2.488 -.35 -.224 -.413 0.631 0.058 0.01 0.034 2.988 1 0.498 -.049 0.18 0.25 1 1 1 0 1 0 0 0 0;1.527 0.629 2.453 -.358 -.208 -.427 0.635 0.041 0.011 0.034 2.947 1 0.497 -.056 0.18 0.25 1 1 1 0 1 0 0 0 0;1.52 0.552 2.417 -.366 -.191 -.441 0.637 0.014 0.011 0.034 2.904 1 0.494 -.075 0.18 0.25 1 0 0 0 0 -1 0 0 0;1.503 0.497 2.38 -.359 -.176 -.455 0.628 -.005 0.011 0.034 2.859 1 0.492 -.088 0.18 0.25 1 0 0 0 0 -1 0 0 0;1.479 0.462 2.341 -.35 -.177 -.469 0.619 -.009 0.01 0.034 2.814 1 0.491 -.095 0.18 0.25 1 0 0 0 0 -1 0 0 0;1.454 0.436 2.302 -.34 -.182 -.483 0.61 -.008 0.01 0.034 2.766 1 0.49 -.099 0.18 0.25 1 0 0 0 0 -1 0 0 0;1.428 0.414 2.261 -.33 -.187 -.497 0.602 -.006 0.01 0.034 2.718 1 0.49 -.102 0.18 0.25 1 0 0 0 0 -1 0 0 0;1.402 0.395 2.219 -.319 -.19 -.511 0.593 -.004 0.01 0.034 2.668 1 0.489 -.103 0.18 0.25 1 0 0 0 0 -1 0 0 0;1.376 0.377 2.175 -.307 -.192 -.524 0.584 -.002 0.01 0.034 2.616 1 0.489 -.104 0.18 0.25 1 0 0 0 0 -1 0 0 0;1.351 0.36 2.131 -.306 -.194 -.538 0.583 -.001 0.01 0.034 2.564 1 0.489 -.105 0.18 0.25 1 1 0 0 0 0 0 0 0;1.326 0.343 2.085 -.316 -.194 -.552 0.59 -.001 0.01 0.034 2.51 1 0.489 -.106 0.18 0.25 1 1 0 0 0 0 0 0 0;1.299 0.327 2.039 -.324 -.195 -.566 0.596 -.001 0.01 0.034 2.454 1 0.488 -.106 0.18 0.25 1 1 0 0 0 0 0 0 0;1.272 0.31 1.991 -.333 -.195 -.58 0.602 0 0.01 0.034 2.397 1 0.488 -.107 0.18 0.25 1 1 0 0 0 0 0 0 0;1.244 0.294 1.942 -.341 -.195 -.594 0.608 0 0.01 0.034 2.339 1 0.488 -.108 0.18 0.25 1 1 0 0 0 0 0 0 0;1.215 0.278 1.891 -.349 -.195 -.608 0.614 0 0.01 0.034 2.279 1 0.488 -.108 0.18 0.25 1 1 0 0 0 0 0 0 0;1.185 0.261 1.84 -.357 -.195 -.622 0.619 0 0.01 0.034 2.218 1 0.488 -.109 0.18 0.25 1 1 0 0 0 0 0 0 0;1.155 0.245 1.775 -.38 -.195 -.839 0.637 0 0.162 0.049 2.155 1 0.488 -.109 0.178 0.25 1 1 0 1 0 -1 1 1 1;1.121 0.229 1.704 -.407 -.195 -.863 0.657 0 0.17 0.07 2.092 1 0.488 -.11 0.175 0.25 0 1 0 1 0 -1 1 1 1;1.1 0.254 1.615 -.439 -.217 -.886 0.676 0.004 0.178 0.092 2.026 1 0.488 -.11 0.172 0.25 0 1 0 1 0 0 1 1 1;1.097 0.291 1.505 -.483 -.249 -.899 0.698 0.01 0.176 0.116 1.96 0.998 0.488 -.111 0.17 0.25 0 1 0 1 0 0 1 1 1;1.106 0.314 1.38 -.54 -.277 -.904 0.722 0.015 0.163 0.142 1.892 0.994 0.487 -.112 0.167 0.25 0 1 0 1 0 0 0 1 0;1.124 0.324 1.242 -.608 -.3 -.866 0.745 0.017 0.115 0.168 1.822 0.988 0.486 -.113 0.164 0.25 0 1 0 1 0 0 0 1 0;1.145 0.324 1.092 -.686 -.318 -.817 0.767 0.018 0.055 0.193 1.752 0.977 0.482 -.115 0.161 0.25 0 1 0 1 0 0 0 1 0;1.162 0.316 0.93 -.771 -.333 -.753 0.784 0.017 -.017 0.217 1.68 0.958 0.476 -.117 0.158 0.25 0 1 0 0 0 1 0 1 0;1.161 0.281 0.782 -.852 -.326 -.692 0.795 0.016 -.089 0.239 1.606 0.938 0.467 -.116 0.156 0.25 0 1 0 -1 0 0 0 1 0;1.135 0.238 0.656 -.92 -.31 -.639 0.8 0.017 -.152 0.261 1.531 0.918 0.456 -.114 0.153 0.25 0 1 0 -1 0 0 0 1 0;1.087 0.197 0.553 -.975 -.293 -.598 0.804 0.025 -.203 0.283 1.455 0.901 0.447 -.106 0.15 0.25 0 1 0 -1 -1 1 0 1 0;1.022 0.153 0.475 -1.018 -.265 -.577 0.808 0.051 -.242 0.304 1.377 0.889 0.44 -.086 0.147 0.25 0 1 0 -1 -1 1 0 1 0;0.943 0.118 0.413 -1.05 -.242 -.571 0.812 0.092 -.266 0.324 1.299 0.878 0.435 -.057 0.145 0.25 0 1 0 -1 -1 -1 0 1 0;0.855 0.108 0.361 -1.071 -.249 -.571 0.818 0.134 -.279 0.345 1.218 0.87 0.434 -.031 0.142 0.25 0 1 0 -1 -1 1 0 1 0;0.76 0.097 0.322 -1.083 -.253 -.591 0.824 0.191 -.275 0.365 1.137 0.866 0.435 0.006 0.139 0.25 0 1 0 -1 0 -1 0 1 0;0.66 0.095 0.287 -1.085 -.278 -.617 0.831 0.238 -.263 0.384 1.054 0.871 0.438 0.032 0.136 0.25 0 1 0 -1 0 -1 0 1 0;0.558 0.097 0.252 -1.077 -.328 -.646 0.841 0.271 -.249 0.404 0.969 0.886 0.444 0.048 0.133 0.25 0 1 0 -1 -1 -1 0 1 0;0.454 0.102 0.213 -1.054 -.411 -.673 0.85 0.301 -.236 0.423 0.883 0.906 0.45 0.058 0.131 0.25 0 1 0 0 0 -1 0 1 0;0.354 0.097 0.166 -1.027 -.516 -.68 0.859 0.322 -.235 0.441 0.796 0.921 0.456 0.062 0.128 0.25 0 1 0 -1 0 -1 0 1 0;0.258 0.078 0.116 -.989 -.634 -.671 0.871 0.334 -.234 0.459 0.708 0.925 0.464 0.062 0.125 0.25 0 1 0 1 0 -1 0 1 0;0.287 0.046 0.154 0.678 -.145 0.016 0.823 0.29 -.194 0.463 0.72 0.968 0.485 0.051 0.122 0.25 0 1 0 -1 1 1 0 0 0;0.32 0.011 0.201 0.661 -.175 0.098 0.852 0.262 -.078 0.465 0.736 0.993 0.497 0.035 0.122 0.25 0 1 0 -1 -1 -1 1 1 0;0.321 0.053 0.262 0.48 0.316 0.12 0.972 -.137 0.12 0.466 0.75 0.977 0.498 0.02 0.12 0 0 1 0 -1 -1 -1 1 1 0;0.324 0.14 0.292 0.441 0.339 0.106 0.966 -.102 0.261 0.465 0.763 0.892 0.489 0.035 0.117 0 0 1 0 -1 -1 -1 0 1 0;0.329 0.24 0.287 0.406 0.361 0.065 0.955 -.028 0.365 0.463 0.775 0.749 0.477 0.066 0.114 0 0 1 0 -1 -1 -1 0 1 0;0.332 0.336 0.255 0.373 0.373 0.017 0.938 0.065 0.445 0.458 0.785 0.563 0.462 0.104 0.111 0 0 1 0 -1 -1 0 1 1 0;0.336 0.421 0.201 0.363 0.34 -.047 0.898 0.199 0.516 0.452 0.794 0.344 0.444 0.147 0.108 0 0 1 0 -1 -1 0 1 1 0;0.353 0.484 0.118 0.359 0.288 -.103 0.87 0.336 0.522 0.45 0.801 0.122 0.432 0.188 0.106 0 0 1 0 1 1 1 0 1 0;0.382 0.518 0.016 0.355 0.232 -.141 0.856 0.453 0.485 0.448 0.806 -.107 0.424 0.221 0.103 0 0 1 0 0 1 1 1 1 0;0.42 0.525 -.071 0.357 0.174 -.146 0.83 0.554 0.456 0.446 0.811 -.337 0.413 0.247 0.1 0 0 1 0 0 1 1 1 1 0;0.466 0.51 -.144 0.357 0.12 -.128 0.804 0.644 0.414 0.445 0.814 -.549 0.402 0.27 0.097 0 0 1 0 -1 1 1 1 1 0;0.521 0.476 -.203 0.353 0.076 -.095 0.784 0.72 0.355 0.443 0.815 -.729 0.392 0.29 0.095 0 0 1 0 -1 1 1 1 1 0;0.579 0.427 -.241 0.342 0.044 -.052 0.773 0.781 0.281 0.441 0.815 -.869 0.385 0.306 0.092 0 0 1 0 -1 1 1 1 1 0;0.64 0.369 -.261 0.323 0.026 -.005 0.773 0.825 0.191 0.44 0.813 -.961 0.38 0.318 0.089 0 0 1 0 -1 1 0 1 1 0;0.692 0.306 -.276 0.305 0.03 0.034 0.781 0.841 0.073 0.439 0.81 -.998 0.38 0.324 0.086 0 0 1 0 1 1 1 0 1 0;0.731 0.234 -.304 0.289 0.048 0.051 0.8 0.822 -.084 0.438 0.806 -.983 0.384 0.319 0.083 0 0 1 0 -1 1 1 0 1 0;0.779 0.164 -.287 0.271 0.072 0.069 0.829 0.772 -.198 0.437 0.8 -.913 0.392 0.302 0.081 0 0 1 0 1 1 1 0 1 0;0.812 0.098 -.281 0.255 0.1 0.066 0.855 0.696 -.328 0.436 0.793 -.799 0.399 0.276 0.078 0 0 1 0 1 1 1 0 1 0;0.839 0.033 -.274 0.242 0.127 0.047 0.878 0.589 -.451 0.435 0.784 -.642 0.406 0.237 0.075 0 0 1 0 0 1 1 0 1 0;0.876 -.021 -.208 0.228 0.149 0.032 0.927 0.468 -.495 0.435 0.774 -.447 0.422 0.191 0.072 0 0 1 0 1 1 1 0 1 0;0.903 -.058 -.154 0.218 0.166 0.003 0.961 0.34 -.531 0.434 0.762 -.233 0.434 0.142 0.07 0 0 1 0 1 1 1 0 1 0;0.922 -.084 -.124 0.21 0.171 -.037 0.979 0.213 -.565 0.433 0.749 -.023 0.439 0.092 0.067 0 0 1 0 -1 1 1 1 1 0;0.938 -.102 -.106 0.206 0.164 -.064 0.991 0.133 -.568 0.432 0.735 0.1 0.443 0.056 0.064 0 0 1 0 -1 1 1 1 1 0;0.953 -.123 -.095 0.204 0.155 -.082 1.002 0.077 -.559 0.429 0.719 0.165 0.447 0.029 0.061 0 0 1 0 -1 1 0 1 1 0;0.965 -.151 -.088 0.204 0.144 -.095 1.012 0.025 -.546 0.425 0.702 0.205 0.45 0.002 0.058 0 0 1 0 -1 1 0 1 1 0;0.974 -.19 -.083 0.206 0.13 -.107 1.019 -.033 -.533 0.421 0.683 0.239 0.451 -.027 0.056 0 0 1 0 -1 1 0 1 1 0;0.979 -.237 -.078 0.207 0.115 -.118 1.022 -.094 -.518 0.415 0.663 0.267 0.45 -.058 0.053 0 0 1 0 -1 -1 0 1 1 0;0.985 -.275 -.075 0.207 0.1 -.128 1.024 -.142 -.504 0.407 0.641 0.291 0.448 -.084 0.05 0 0 1 0 -1 -1 0 1 1 0;0.991 -.305 -.074 0.206 0.087 -.137 1.025 -.177 -.491 0.399 0.618 0.311 0.446 -.105 0.047 0 0 1 0 -1 -1 0 0 1 0;1 -.326 -.074 0.203 0.075 -.146 1.027 -.201 -.477 0.388 0.594 0.329 0.444 -.121 0.045 0 0 1 0 -1 -1 -1 0 1 0;1.011 -.34 -.063 0.2 0.06 -.157 1.03 -.228 -.457 0.376 0.568 0.375 0.444 -.137 0.042 0 0 1 0 -1 -1 -1 0 1 0;1.026 -.346 -.03 0.198 0.041 -.165 1.04 -.258 -.417 0.363 0.541 0.448 0.446 -.155 0.039 0 0 1 0 -1 -1 0 0 1 0;1.044 -.339 0.017 0.199 0.023 -.169 1.057 -.273 -.361 0.348 0.512 0.517 0.451 -.166 0.036 0 0 1 0 -1 -1 0 0 1 0;1.063 -.32 0.074 0.202 0.009 -.167 1.079 -.269 -.294 0.331 0.482 0.569 0.459 -.168 0.033 0 0 1 0 0.48 -.756 -1 0 0 0;1.082 -.286 0.135 0.209 -.001 -.159 1.097 -.258 -.229 0.313 0.45 0.63 0.466 -.166 0.033 0 0 1 0 0.528 -.535 -.874 0 0 0;1.101 -.238 0.19 0.215 -.013 -.151 1.112 -.24 -.169 0.294 0.417 0.704 0.473 -.158 0.033 0 0 1 0 0.567 -.354 -.197 0 0 0;1.12 -.181 0.23 0.219 -.023 -.143 1.123 -.214 -.122 0.273 0.383 0.772 0.478 -.146 0.033 0 0 1 0 0.559 -.197 -.063 0 0 0;1.139 -.122 0.254 0.223 -.03 -.136 1.132 -.181 -.091 0.251 0.347 0.826 0.483 -.13 0.033 0 0 1 0 0.512 -.071 -.031 0 0 0;1.158 -.066 0.262 0.226 -.034 -.131 1.138 -.146 -.074 0.227 0.31 0.868 0.486 -.113 0.033 0 0 1 0 0.425 0.031 -.024 0 0 0;1.178 -.015 0.258 0.228 -.037 -.128 1.142 -.112 -.071 0.202 0.272 0.9 0.489 -.096 0.033 0 0 1 0 0.339 0.11 -.016 0 0 0;1.197 0.031 0.244 0.229 -.039 -.126 1.145 -.081 -.077 0.175 0.232 0.924 0.492 -.08 0.033 0 0 1 0 0.339 0.11 -.016 0 0 0;1.216 0.07 0.223 0.23 -.041 -.125 1.145 -.053 -.09 0.148 0.19 0.943 0.494 -.065 0.033 0 0 1 0 0.205 0.181 -.016 0 0 0;1.215 0.092 0.239 -.081 -.218 0.498 1.145 -.03 -.108 0.118 0.201 0.958 0.495 -.053 0.033 0 0 1 0 0.134 0.205 -.008 0 0 0;1.21 0.107 0.265 -.071 -.199 0.506 1.143 -.011 -.128 0.088 0.224 0.969 0.497 -.042 0.033 0 0 1 0 0.134 0.205 -.008 0 0 0;1.209 0.129 0.271 -.055 -.162 0.491 1.139 -.004 -.144 0.057 0.247 0.983 0.498 -.032 0.033 0 0 1 1 0 1 0 0 0 0;1.215 0.151 0.24 -.031 -.099 0.366 1.128 -.024 -.092 0.034 0.267 0.999 0.499 -.029 0.033 0.25 1 1 1 0 1 0 0 0 0;1.221 0.117 0.233 -.024 -.126 0.184 1.122 -.027 0.019 0.029 0.287 1 0.498 -.043 0.033 0.25 1 1 1 0 1 0 0 0 0;1.223 0.05 0.246 -.031 -.18 0.155 1.12 -.035 0.029 0.03 0.304 1 0.496 -.066 0.033 0.25 1 1 0 0 0 0 0 0 0;1.22 -.008 0.26 -.039 -.215 0.144 1.118 -.045 0.027 0.032 0.321 1 0.493 -.084 0.033 0.25 1 1 0 0 0 0 0 0 0;1.216 -.051 0.272 -.045 -.253 0.135 1.118 -.038 0.024 0.033 0.336 1 0.491 -.095 0.033 0.25 1 1 0 0 0 0 0 0 0;1.211 -.088 0.283 -.049 -.282 0.123 1.117 -.028 0.022 0.034 0.349 1 0.489 -.103 0.033 0.25 1 1 0 0 0 0 0 0 0;1.206 -.121 0.293 -.053 -.304 0.111 1.117 -.019 0.02 0.034 0.361 1 0.488 -.108 0.033 0.25 1 1 0 0 0 0 0 0 0;1.201 -.153 0.301 -.055 -.318 0.098 1.117 -.013 0.019 0.034 0.372 1 0.487 -.113 0.033 0.25 1 1 0 0 0 0 0 0 0;1.196 -.184 0.309 -.058 -.328 0.084 1.117 -.009 0.019 0.034 0.381 1 0.486 -.117 0.033 0.25 1 1 0 0 0 0 0 0 0;1.191 -.214 0.315 -.059 -.334 0.069 1.117 -.006 0.019 0.034 0.388 1 0.485 -.12 0.033 0.25 1 1 0 0 0 0 0 0 0;1.185 -.243 0.32 -.061 -.338 0.055 1.117 -.004 0.019 0.034 0.394 1 0.484 -.124 0.033 0.25 1 1 0 0 0 0 0 0 0;1.18 -.273 0.324 -.062 -.341 0.041 1.117 -.002 0.019 0.034 0.399 1 0.483 -.127 0.033 0.25 1 1 0 0 0 0 0 0 0;1.174 -.302 0.327 -.064 -.342 0.026 1.117 -.002 0.019 0.034 0.402 1 0.483 -.131 0.033 0.25 1 1 0 0 0 0 0 0 0;1.169 -.331 0.328 -.065 -.343 0.012 1.117 -.001 0.019 0.034 0.404 1 0.482 -.134 0.033 0.25 1 1 0 0 0 0 0 0 0;1.163 -.36 0.328 -.066 -.344 -.003 1.117 -.001 0.019 0.034 0.405 1 0.481 -.138 0.033 0.25 1 1 0 0 0 0 0 0 0;1.158 -.388 0.327 -.068 -.344 -.017 1.117 0 0.019 0.034 0.404 1 0.479 -.142 0.033 0.25 1 1 0 0 0 0 0 0 0;1.152 -.417 0.325 -.069 -.344 -.032 1.117 0 0.019 0.034 0.401 1 0.478 -.146 0.033 0.25 1 1 0 0 0 0 0 0 0;1.146 -.446 0.322 -.07 -.344 -.046 1.117 0 0.019 0.034 0.397 1 0.477 -.15 0.033 0.25 1 1 0 0 0 0 0 0 0;1.14 -.475 0.317 -.071 -.344 -.061 1.117 0 0.019 0.034 0.392 1 0.475 -.154 0.033 0.25 1 1 0 0 0 0 0 0 0;1.134 -.503 0.311 -.073 -.343 -.075 1.117 0 0.019 0.034 0.385 1 0.474 -.159 0.033 0.25 1 1 0 0 0 0 0 0 0;1.128 -.532 0.304 -.065 -.343 -.089 1.111 0 0.019 0.034 0.377 1 0.472 -.164 0.033 0.25 1 0 0 1 0 1 0 0 0;1.124 -.56 0.296 -.055 -.343 -.103 1.102 0 0.019 0.034 0.367 1 0.47 -.169 0.033 0.25 1 0 0 1 0 1 0 0 0;1.121 -.586 0.287 -.046 -.335 -.118 1.095 -.003 0.018 0.034 0.356 1 0.469 -.174 0.033 0.25 1 0 -1 0 -1 0 0 0 1;1.133 -.583 0.277 -.037 -.308 -.132 1.094 0.005 0.018 0.034 0.343 1 0.471 -.167 0.033 0.25 1 0 -1 0 -1 0 0 0 1;1.157 -.552 0.265 -.022 -.273 -.146 1.091 0.03 0.018 0.034 0.329 1 0.477 -.15 0.033 0.25 1 0 -1 0 -1 0 0 0 1;1.177 -.529 0.253 -.011 -.263 -.16 1.088 0.064 0.018 0.034 0.314 1 0.481 -.137 0.033 0.25 1 1 1 0 1 0 0 0 0;1.174 -.555 0.239 -.011 -.253 -.174 1.087 0.052 0.018 0.034 0.297 1 0.478 -.145 0.033 0.25 1 1 1 0 1 0 0 0 0;1.154 -.613 0.223 -.02 -.254 -.188 1.087 0.019 0.018 0.034 0.279 1 0.471 -.167 0.033 0.25 1 1 1 0 1 0 0 0 0;1.136 -.663 0.207 -.025 -.238 -.203 1.085 -.02 0.018 0.034 0.259 1 0.464 -.185 0.033 0.25 1 1 -1 0 -1 0 0 0 0;1.144 -.664 0.189 -.021 -.224 -.217 1.084 -.014 0.018 0.034 0.238 1 0.464 -.185 0.033 0.25 1 1 -1 0 -1 0 0 0 0;1.168 -.638 0.17 -.013 -.2 -.231 1.083 0.009 0.018 0.034 0.215 1 0.468 -.175 0.033 0.25 1 1 -1 0 -1 0 0 0 0;1.198 -.594 0.151 -.004 -.158 -.245 1.082 0.03 0.018 0.034 0.191 1 0.474 -.159 0.033 0.25 1 1 -1 0 -1 0 0 0 0;1.22 -.536 0.155 -.143 -.103 0.139 1.078 0.046 0.018 0.034 0.196 1 0.48 -.14 0.033 0.25 1 1 -1 0 -1 0 0 0 0
0.789 1.904 1.79 -.764 -.252 0.661 0.995 0.035 0.017 0.034 2.166 1 -.499 -.035 0.156 0.25 1 1 1 0 1 0 0 0 1;0.755 1.871 1.844 -.766 -.247 0.646 0.994 0.024 0.017 0.034 2.232 1 -.499 -.027 0.156 0.25 1 1 1 0 1 0 0 0 1;0.767 1.819 1.898 -.774 -.235 0.631 0.993 -.002 0.017 0.034 2.297 1 -.5 -.006 0.156 0.25 1 1 1 0 1 0 0 0 1;0.765 1.771 1.952 -.796 -.203 0.615 1.002 -.041 0.017 0.034 2.361 1 -.5 0.012 0.154 0.25 1 1 -1 0 -1 1 0 1 0;0.69 1.757 2.003 -.815 -.202 0.6 1.017 -.039 0.017 0.034 2.423 1 -.5 0.009 0.151 0.25 1 1 -1 0 -1 1 0 1 0;0.562 1.761 2.052 -.829 -.219 0.585 1.033 -.013 0.017 0.034 2.483 1 -.5 -.007 0.148 0.25 1 0 -1 0 -1 0 0 0 1;0.4 1.77 2.098 -.82 -.236 0.569 1.036 0.023 0.017 0.034 2.542 1 -.499 -.034 0.147 0.25 1 0 -1 0 -1 0 0 0 1;0.213 1.773 2.142 -.802 -.255 0.555 1.031 0.066 0.017 0.034 2.599 1 -.495 -.067 0.147 0.25 1 0 -1 0 -1 0 0 0 1;0.024 1.762 2.185 -.778 -.288 0.54 1.02 0.121 0.017 0.034 2.655 1 -.49 -.101 0.147 0.25 1 0 1 1 1 1 0 0 0;-.111 1.738 2.228 -.757 -.298 0.526 1.008 0.147 0.017 0.034 2.71 1 -.485 -.12 0.147 0.25 1 0 1 1 1 1 0 0 0;-.193 1.713 2.27 -.746 -.278 0.511 1 0.137 0.017 0.034 2.763 1 -.484 -.125 0.147 0.25 1 0 1 1 1 1 0 0 0;-.232 1.695 2.312 -.741 -.24 0.496 0.995 0.103 0.017 0.034 2.814 1 -.486 -.118 0.147 0.25 1 1 0 0 0 0 0 0 0;-.264 1.681 2.354 -.745 -.189 0.481 0.997 0.057 0.017 0.034 2.864 1 -.488 -.109 0.147 0.25 1 1 0 0 0 0 0 0 0;-.308 1.669 2.393 -.748 -.157 0.466 0.997 0.028 0.017 0.034 2.912 1 -.489 -.103 0.147 0.25 1 1 0 0 0 0 0 0 0;-.359 1.658 2.432 -.749 -.139 0.451 0.997 0.012 0.017 0.034 2.959 1 -.49 -.099 0.147 0.25 1 0 -1 0 -1 0 0 0 1;-.446 1.642 2.469 -.744 -.12 0.436 0.995 0.004 0.017 0.034 3.005 1 -.489 -.105 0.147 0.25 1 0 -1 0 -1 0 0 0 1;-.57 1.614 2.503 -.737 -.122 0.421 0.992 0.023 0.017 0.034 3.049 1 -.484 -.123 0.147 0.25 1 0 -1 0 -1 0 0 0 1;-.716 1.571 2.536 -.728 -.137 0.407 0.988 0.058 0.017 0.034 3.091 1 -.478 -.148 0.147 0.25 1 0 -1 0 -1 0 0 0 1;-.865 1.517 2.568 -.714 -.161 0.392 0.979 0.102 0.016 0.034 3.132 1 -.469 -.174 0.147 0.25 1 0 0 0 0 0 0 0 0;-1 1.458 2.598 -.699 -.171 0.377 0.968 0.132 0.016 0.034 3.171 1 -.459 -.197 0.147 0.25 1 0 0 0 0 0 0 0 0;-1.123 1.398 2.627 -.684 -.164 0.363 0.956 0.147 0.016 0.034 3.209 1 -.45 -.217 0.147 0.25 1 0 0 0 0 0 0 0 0;-1.221 1.351 2.656 -.671 -.152 0.348 0.945 0.152 0.016 0.034 3.246 1 -.444 -.23 0.147 0.25 1 0 1 1 1 1 0 0 0;-1.28 1.337 2.684 -.663 -.122 0.334 0.938 0.131 0.016 0.034 3.281 1 -.444 -.23 0.147 0.25 1 0 1 1 1 1 0 0 0;-1.306 1.357 2.711 -.657 -.082 0.319 0.934 0.091 0.016 0.034 3.314 1 -.449 -.219 0.147 0.25 1 0 1 1 1 1 0 0 0;-1.301 1.406 2.738 -.65 -.044 0.304 0.93 0.043 0.016 0.034 3.347 1 -.459 -.198 0.147 0.25 1 0 1 1 1 1 0 0 0;-1.27 1.475 2.764 -.641 -.02 0.29 0.923 -.001 0.016 0.034 3.377 1 -.47 -.17 0.147 0.25 1 0 1 1 1 1 0 0 0;-1.218 1.557 2.789 -.631 -.013 0.275 0.913 -.037 0.015 0.034 3.406 1 -.481 -.136 0.147 0.25 1 0 0 0 0 1 0 0 0;-1.181 1.619 2.813 -.622 -.01 0.26 0.902 -.064 0.015 0.034 3.434 1 -.488 -.108 0.147 0.25 1 0 0 0 0 1 0 0 0;-1.172 1.659 2.836 -.613 -.032 0.246 0.892 -.064 0.015 0.034 3.46 1 -.492 -.089 0.147 0.25 1 0 0 0 0 1 0 0 0;-1.181 1.682 2.856 -.603 -.062 0.231 0.882 -.052 0.015 0.034 3.485 1 -.494 -.076 0.147 0.25 1 0 -1 0 -1 0 0 0 1;-1.242 1.663 2.871 -.674 -.192 0.155 0.881 -.044 0.015 0.034 3.503 1 -.494 -.077 0.147 0.25 1 0 -1 0 -1 0 0 0 1;-1.353 1.605 2.883 -.665 -.207 0.14 0.881 -.02 0.015 0.034 3.519 1 -.491 -.093 0.147 0.25 1 0 -1 0 -1 0 0 0 1;-1.485 1.52 2.892 -.65 -.23 0.126 0.877 0.016 0.015 0.034 3.533 1 -.486 -.117 0.25 0.25 1 0 1 -1 1 0 0 0 0;-1.567 1.472 2.901 -.633 -.253 0.112 0.868 0.042 0.015 0.034 3.546 1 -.484 -.125 0.25 0.25 1 0 1 -1 1 0 0 0 0;-1.599 1.473 2.909 -.625 -.249 0.097 0.859 0.034 0.014 0.034 3.557 1 -.486 -.118 0.25 0.25 1 0 1 -1 1 0 0 0 0;-1.593 1.514 2.917 -.626 -.238 0.083 0.853 0.01 0.014 0.034 3.567 1 -.49 -.098 0.25 0.25 1 1 1 0 1 0 0 0 0;-1.558 1.58 2.925 -.637 -.231 0.068 0.851 -.016 0.014 0.034 3.576 1 -.495 -.07 0.25 0.25 1 1 1 0 1 0 0 0 0;-1.503 1.66 2.932 -.651 -.234 0.053 0.848 -.039 0.014 0.034 3.583 1 -.499 -.036 0.25 0.25 1 1 1 0 1 0 0 0 0;-1.433 1.743 2.938 -.666 -.246 0.038 0.842 -.055 0.014 0.034 3.588 1 -.5 0.001 0.25 0.25 1 1 1 0 1 0 0 0 0;-1.354 1.822 2.942 -.683 -.267 0.024 0.836 -.064 0.014 0.034 3.592 1 -.498 0.038 0.25 0.25 1 1 1 0 1 0 0 0 0;-1.271 1.893 2.946 -.702 -.295 0.009 0.829 -.067 0.014 0.034 3.595 1 -.494 0.076 0.25 0.25 1 1 1 0 1 0 0 0 0;-1.189 1.953 2.949 -.723 -.325 -.006 0.823 -.066 0.014 0.034 3.596 1 -.487 0.112 0.25 0.25 1 0 1 -1 1 0 0 0 0;-1.094 2.021 2.942 -.732 -.352 -.026 0.806 -.064 0.019 0.034 3.596 1 -.478 0.146 0.25 0.25 1 0 1 -1 1 0 0 0 0;-.798 2.104 2.974 -.737 -.376 -.041 0.785 -.064 0.007 0.039 3.594 0.998 -.466 0.179 0.25 0.25 1 0 1 -1 1 0 0 0 0;-.123 2.153 3.022 -.728 -.405 -.082 0.741 -.059 -.009 0.055 3.591 0.967 -.439 0.212 0.25 0.25 1 0 1 -1 1 0 0 0 0;0.545 2.011 3.033 -.71 -.446 -.147 0.692 -.029 -.022 0.088 3.586 0.889 -.399 0.218 0.25 0.25 1 0 1 -1 1 0 0 0 0;1.136 2.01 2.806 -.724 -.467 -.189 0.656 -.02 -.019 0.134 3.58 0.779 -.343 0.232 0.25 0.25 1 0 1 -1 1 0 0 0 0;1.634 1.884 2.561 -.749 -.475 -.241 0.625 -.011 -.012 0.192 3.573 0.645 -.278 0.232 0.25 0.25 1 0 1 -1 1 0 0 0 0;2.002 1.78 2.263 -.793 -.474 -.261 0.608 -.009 -.014 0.258 3.564 0.512 -.214 0.233 0.25 0.25 1 0 1 -1 1 0 0 0 0;2.353 1.648 1.876 -.844 -.483 -.251 0.588 0.001 -.027 0.328 3.553 0.353 -.135 0.233 0.25 0.25 1 1 1 0 1 0 0 0 0;2.627 1.449 1.484 -.913 -.475 -.239 0.578 0.007 -.036 0.402 3.541 0.193 -.053 0.226 0.25 0.25 1 1 1 0 1 0 0 0 0;2.789 1.238 1.14 -.983 -.451 -.219 0.573 0 -.037 0.476 3.528 0.073 0.014 0.224 0.25 0.25 1 1 0 0 0 0 0 0 0;2.822 1.065 0.958 -1.03 -.413 -.248 0.572 -.014 -.01 0.55 3.514 0.007 0.052 0.214 0.25 0.25 1 1 0 0 0 0 0 0 0;2.773 0.956 0.902 -1.053 -.403 -.268 0.569 -.011 0.004 0.624 3.497 -.015 0.065 0.205 0.25 0.25 1 1 0 0 0 0 0 0 0;2.687 0.893 0.902 -1.064 -.4 -.28 0.565 -.007 0.012 0.697 3.48 -.007 0.063 0.204 0.25 0.25 1 1 0 0 0 0 0 0 0;2.593 0.851 0.901 -1.081 -.405 -.283 0.568 0 0.012 0.769 3.461 0.002 0.06 0.204 0.249 0.25 1 1 0.646 0 0.646 0 0 1 0;2.513 0.763 0.892 -1.118 -.4 -.283 0.58 0.005 0.011 0.843 3.441 0.008 0.062 0.203 0.246 0.25 1 1 0.606 0 0.606 0 0 1 0;2.438 0.65 0.876 -1.159 -.378 -.283 0.593 0.001 0.01 0.917 3.419 0.011 0.066 0.2 0.243 0.25 1 1 0.512 0 0.512 0 0 1 0;2.358 0.537 0.858 -1.201 -.353 -.283 0.605 -.004 0.01 0.991 3.396 0.013 0.072 0.197 0.24 0.25 1 1 0.394 0 0.394 0 0 1 0;2.27 0.434 0.837 -1.241 -.329 -.284 0.617 -.007 0.01 1.067 3.371 0.014 0.078 0.194 0.237 0.25 1 1 0.276 0 0.276 0 0 1 0;2.175 0.349 0.815 -1.277 -.31 -.284 0.629 -.008 0.01 1.143 3.345 0.014 0.082 0.191 0.235 0.25 1 1 0.165 0 0.165 0 0 1 0;2.073 0.283 0.792 -1.311 -.296 -.285 0.64 -.008 0.011 1.22 3.318 0.015 0.085 0.189 0.232 0.25 1 1 0.071 0 0.071 0 0 1 0;1.965 0.232 0.768 -1.343 -.286 -.285 0.652 -.006 0.011 1.298 3.289 0.015 0.087 0.187 0.229 0.25 1 1 -.031 0 -.031 0 0 1 0;1.853 0.197 0.745 -1.371 -.28 -.286 0.663 -.003 0.011 1.376 3.258 0.015 0.088 0.186 0.226 0.25 1 1 -.094 0 -.094 0 0 1 0;1.737 0.173 0.721 -1.398 -.277 -.286 0.673 0 0.011 1.456 3.227 0.015 0.088 0.185 0.224 0.25 1 1 -.157 0 -.157 0 0 1 0;1.618 0.158 0.697 -1.423 -.277 -.286 0.684 0.003 0.011 1.536 3.194 0.015 0.086 0.185 0.221 0.25 1 1 -.157 0 -.157 0 0 1 0;1.497 0.149 0.674 -1.446 -.278 -.286 0.693 0.006 0.012 1.618 3.159 0.015 0.084 0.185 0.218 0.25 1 1 -.213 0 -.213 0 0 1 0;1.374 0.144 0.65 -1.467 -.282 -.286 0.703 0.009 0.012 1.701 3.123 0.015 0.082 0.185 0.215 0.25 1 1 -.26 0 -.26 0 0 1 0;1.248 0.142 0.613 -1.485 -.288 -.489 0.71 0.012 0.164 1.786 3.086 0.015 0.078 0.186 0.212 0.25 1 1 -.323 0 0 0 1 1 0;1.121 0.139 0.572 -1.501 -.304 -.499 0.716 0.021 0.171 1.873 3.047 0.015 0.075 0.187 0.21 0.25 0 1 0 0 0 0 1 1 0;0.993 0.13 0.529 -1.519 -.329 -.531 0.723 0.038 0.196 1.96 3.007 0.015 0.071 0.188 0.207 0.25 0 1 0 1 0 0 1 1 0;0.867 0.117 0.475 -1.541 -.353 -.55 0.732 0.053 0.213 2.048 2.965 0.007 0.072 0.188 0.204 0.25 0 1 0 1 0 0 1 1 0;0.746 0.098 0.411 -1.571 -.376 -.547 0.744 0.068 0.221 2.136 2.922 -.013 0.079 0.189 0.201 0.25 0 1 0 1 0 0 1 1 0;0.625 0.075 0.341 -1.608 -.397 -.521 0.758 0.082 0.218 2.225 2.878 -.047 0.093 0.19 0.199 0.25 0 1 0 1 0 0 1 1 0;0.503 0.049 0.274 -1.649 -.418 -.453 0.774 0.096 0.189 2.315 2.832 -.091 0.111 0.19 0.196 0.25 0 1 0 0 0 0 0 1 0;0.374 0.018 0.216 -1.687 -.438 -.574 0.79 0.109 0.302 2.406 2.785 -.132 0.128 0.191 0.193 0 0 1 0 0 0 0 1 1 0;0.239 -.015 0.159 -1.72 -.46 -.503 0.803 0.123 0.271 2.495 2.736 -.169 0.144 0.194 0.191 0 0 1 0 1 -1 -1 1 0 0;0.195 -.003 0.232 -.215 -.188 1.22 0.649 0.19 0.183 2.571 2.766 -.106 0.115 0.257 0.191 0 0 1 0 1 -1 1 0 0 0;0.165 0.031 0.339 -.243 -.089 1.225 0.612 0.271 0.181 2.644 2.811 -.053 0.075 0.305 0.191 0 0 1 0 1 1 1 0 0 0;0.133 0.056 0.442 -.261 -.058 1.222 0.572 0.333 0.179 2.716 2.854 -.029 0.04 0.327 0.191 0 0 1 0 1 1 1 0 0 0;0.105 0.058 0.544 -.263 -.082 1.219 0.534 0.377 0.183 2.786 2.895 -.025 0.012 0.327 0.191 0 0 1 0 1 1 1 0 0 0;0.086 0.031 0.646 -.245 -.149 1.216 0.499 0.404 0.194 2.855 2.935 -.033 -.006 0.312 0.191 0 0 1 0 1 1 0 1 0 0;0.083 -.007 0.746 -.208 -.212 1.212 0.469 0.424 0.2 2.923 2.974 -.053 -.015 0.294 0.191 0 0 1 0 1 1 0 1 0 0;0.099 -.051 0.843 -.153 -.263 1.209 0.446 0.437 0.198 2.99 3.011 -.085 -.013 0.279 0.191 0 0 1 0 1 1 0 1 0 0;0.138 -.096 0.935 -.082 -.304 1.205 0.429 0.447 0.19 3.056 3.046 -.129 -.002 0.266 0.191 0 0 1 0 1 -1 0 1 0 0;0.204 -.139 1.021 0.009 -.336 1.198 0.411 0.459 0.176 3.12 3.08 -.186 0.014 0.255 0.191 0 0 1 0 1 -1 0 1 0 0;0.302 -.177 1.097 0.121 -.358 1.184 0.389 0.475 0.156 3.182 3.112 -.253 0.034 0.247 0.191 0 0 1 0 1 -1 0 1 0 0;0.435 -.2 1.158 0.252 -.364 1.16 0.362 0.494 0.132 3.244 3.144 -.33 0.058 0.243 0.191 0 0 1 0 1 -1 -1 1 0 0;0.603 -.169 1.201 0.398 -.32 1.13 0.327 0.518 0.091 3.304 3.173 -.426 0.085 0.255 0.191 0 0 1 0 1 -1 0 0 0 0;0.8 -.106 1.212 0.554 -.255 1.077 0.282 0.541 0.047 3.363 3.201 -.526 0.113 0.272 0.191 0 0 1 0 1 -1 0 0 0 0;1.02 -.014 1.177 0.712 -.175 0.995 0.227 0.56 0.009 3.42 3.228 -.62 0.139 0.291 0.191 0 0 1 0 1 -1 0 0 0 0;1.248 0.112 1.087 0.856 -.079 0.879 0.165 0.575 -.02 3.477 3.253 -.699 0.161 0.312 0.19 0 0 1 0 1 -1 1 0 1 0;1.46 0.234 0.954 0.959 0.001 0.74 0.113 0.584 -.021 3.532 3.277 -.734 0.18 0.323 0.187 0 0 1 0 1 0 1 0 1 0;1.648 0.336 0.789 1.032 0.058 0.591 0.072 0.586 0.005 3.587 3.299 -.719 0.199 0.322 0.185 0 0 1 0 0 1 1 0 1 0;1.804 0.424 0.625 1.074 0.099 0.451 0.046 0.581 0.054 3.64 3.32 -.656 0.219 0.312 0.182 0 0 1 0 0 1 1 0 1 0;1.935 0.505 0.458 1.109 0.132 0.318 0.024 0.566 0.118 3.692 3.339 -.548 0.242 0.292 0.181 0 0 1 0 1 1 1 0 0 0;2.049 0.578 0.28 1.132 0.161 0.186 0.02 0.539 0.189 3.742 3.357 -.408 0.271 0.266 0.181 0 0 1 0 1 1 1 0 0 0;2.145 0.647 0.096 1.139 0.187 0.06 0.034 0.501 0.257 3.791 3.373 -.246 0.304 0.234 0.181 0 0 1 0 0.772 1 1 0 0 0;2.224 0.715 -.084 1.131 0.213 -.055 0.065 0.453 0.319 3.838 3.388 -.069 0.338 0.198 0.181 0 0 1 0 0.504 1 1 0 0 0;2.289 0.785 -.248 1.113 0.241 -.155 0.106 0.394 0.37 3.884 3.401 0.114 0.372 0.158 0.181 0 0 1 0 0.409 1 1 0 0 0;2.346 0.858 -.39 1.089 0.272 -.235 0.154 0.325 0.409 3.928 3.413 0.295 0.403 0.116 0.181 0 0 1 0 0.307 0.496 0.913 0 0 0;2.453 0.559 -.723 0.962 0.461 -.216 0.337 0.033 0.255 3.94 3.424 0.337 0.447 0.058 0.181 0 0 1 0 -.378 -1 1 0 0 0;2.501 0.255 -1 0.984 0.329 -.319 0.365 -.02 0.216 3.942 3.433 0.346 0.47 0.001 0.181 0 0 1 0 -.457 -1 1 0 0 0;2.499 0.007 -1.25 0.982 0.22 -.399 0.378 -.081 0.178 3.942 3.441 0.377 0.48 -.061 0.181 0 0 1 0 -.496 -1 1 0 0 0;2.464 -.165 -1.485 0.965 0.14 -.463 0.378 -.143 0.136 3.941 3.447 0.429 0.478 -.121 0.181 0 0 1 0 -.496 -1 1 0 0 0;2.414 -.25 -1.711 0.941 0.09 -.517 0.367 -.201 0.09 3.939 3.451 0.496 0.467 -.174 0.181 0 0 1 0 -.543 -1 1 0 0 0;2.365 -.244 -1.922 0.914 0.07 -.56 0.348 -.249 0.037 3.935 3.455 0.571 0.45 -.217 0.181 0 0 1 0 -.661 -1 0.795 0 0 0;2.382 -.14 -2.05 0.927 0.1 -.55 0.309 -.293 -.028 3.926 3.456 0.647 0.434 -.242 0.181 0 0 1 0 -.299 -1 0.181 0 0 0;2.415 -.025 -2.15 0.92 0.112 -.555 0.288 -.31 -.075 3.916 3.457 0.705 0.419 -.257 0.181 0 0 1 0 -.543 -1 -.008 0 0 0;2.469 0.088 -2.22 0.917 0.125 -.552 0.269 -.318 -.117 3.905 3.456 0.746 0.407 -.265 0.181 0 0 1 0 -.74 -1 -.063 0 0 0;2.547 0.193 -2.258 0.918 0.138 -.542 0.253 -.321 -.151 3.892 3.453 0.778 0.397 -.268 0.181 0 0 1 0 -.764 -1 -.063 0 0 0;2.65 0.291 -2.263 0.923 0.151 -.524 0.242 -.32 -.179 3.878 3.449 0.804 0.392 -.268 0.181 0 0 1 0 -.709 -1 -.063 0 0 0;2.775 0.386 -2.236 0.932 0.165 -.497 0.236 -.316 -.201 3.862 3.444 0.828 0.391 -.265 0.181 0 0 1 0 -.709 -1 -.063 0 0 0;2.915 0.484 -2.18 0.943 0.182 -.463 0.236 -.31 -.217 3.845 3.437 0.851 0.395 -.259 0.181 0 0 1 0 -.559 -1 -.047 0 0 0;3.062 0.592 -2.098 0.954 0.203 -.424 0.242 -.303 -.229 3.827 3.429 0.873 0.402 -.251 0.181 0 0 1 0 -.339 -1 -.008 0 0 0;3.206 0.72 -1.998 0.963 0.23 -.382 0.251 -.294 -.238 3.807 3.419 0.894 0.411 -.239 0.181 0 0 1 0 -.228 -1 0.008 0 0 0;3.338 0.874 -1.887 0.967 0.265 -.339 0.264 -.283 -.246 3.786 3.408 0.912 0.423 -.225 0.181 0 0 1 0 -.118 -1 0.031 0 0 0;3.451 1.06 -1.768 0.966 0.306 -.297 0.28 -.269 -.252 3.763 3.395 0.929 0.436 -.206 0.181 0 0 1 0 -.055 -1 0.039 0 0 0;3.536 1.284 -1.647 0.957 0.356 -.257 0.299 -.252 -.257 3.739 3.381 0.943 0.449 -.183 0.181 0 0 1 0 -.055 -1 0.039 0 0 0;3.588 1.541 -1.527 0.941 0.413 -.218 0.318 -.231 -.263 3.714 3.366 0.954 0.462 -.155 0.181 0 0 1 0 -.008 -.685 0.055 0 0 0;3.609 1.816 -1.409 0.918 0.471 -.183 0.337 -.209 -.268 3.687 3.349 0.964 0.474 -.126 0.181 0 0 1 0 0.024 -.323 0.055 0 0 0;3.606 2.091 -1.294 0.89 0.526 -.15 0.354 -.185 -.273 3.659 3.331 0.972 0.483 -.096 0.181 0 0 1 0 0.031 -.079 0.055 0 0 0;3.586 2.356 -1.184 0.86 0.576 -.12 0.369 -.162 -.278 3.63 3.311 0.978 0.489 -.067 0.181 0 0 1 0 0.039 0.071 0.047 0 0 0;3.554 2.605 -1.079 0.829 0.62 -.092 0.382 -.139 -.283 3.599 3.29 0.983 0.493 -.041 0.181 0 0 1 0 0.047 0.181 0.039 0 0 0;3.515 2.837 -.98 0.798 0.658 -.067 0.393 -.118 -.289 3.566 3.267 0.987 0.496 -.017 0.181 0 0 1 0 0.039 0.26 0.024 0 0 0;3.474 3.05 -.887 0.769 0.691 -.045 0.402 -.099 -.295 3.532 3.243 0.99 0.497 0.005 0.181 0 0 1 0 0.039 0.307 0.024 0 0 0;3.434 3.245 -.802 0.741 0.718 -.025 0.409 -.081 -.301 3.497 3.218 0.993 0.497 0.024 0.181 0 0 1 0 0.039 0.339 0.016 0 0 0;3.399 3.422 -.723 0.715 0.741 -.007 0.415 -.065 -.307 3.46 3.191 0.995 0.497 0.04 0.181 0 0 1 0 0.039 0.346 0.016 0 0 0;3.372 3.582 -.651 0.692 0.759 0.009 0.421 -.052 -.314 3.422 3.163 0.996 0.496 0.054 0.181 0 0 1 0 0.039 0.331 0.008 0 0 0;3.353 3.727 -.585 0.672 0.773 0.022 0.425 -.04 -.322 3.383 3.133 0.997 0.495 0.066 0.181 0 0 1 0 0.031 0.307 0 0 0 0;3.344 3.857 -.526 0.655 0.784 0.034 0.429 -.03 -.33 3.342 3.102 0.998 0.494 0.075 0.181 0 0 1 0 0.031 0.276 0.008 0 0 0;3.344 3.975 -.474 0.641 0.792 0.044 0.432 -.022 -.338 3.299 3.07 0.999 0.493 0.083 0.181 0 0 1 0 0.024 0.244 0 0 0 0;3.354 4.081 -.426 0.629 0.799 0.053 0.435 -.015 -.346 3.256 3.036 0.999 0.492 0.089 0.181 0 0 1 0 0.024 0.213 0 0 0 0;3.373 4.179 -.384 0.619 0.803 0.061 0.438 -.01 -.355 3.21 3 0.999 0.491 0.094 0.181 0 0 1 0 0.024 0.181 0 0 0 0;3.4 4.268 -.346 0.611 0.806 0.067 0.44 -.006 -.364 3.164 2.964 0.999 0.49 0.097 0.181 0 0 1 0 0.016 0.15 0 0 0 0;3.433 4.351 -.312 0.605 0.807 0.073 0.442 -.003 -.373 3.115 2.926 1 0.49 0.099 0.181 0 0 1 0 0.016 0.118 0 0 0 0;3.472 4.429 -.282 0.6 0.808 0.077 0.444 -.001 -.383 3.066 2.886 1 0.49 0.101 0.181 0 0 1 0 0.016 0.094 0 0 0 0;3.516 4.502 -.254 0.596 0.808 0.082 0.446 0 -.392 3.015 2.845 1 0.489 0.102 0.181 0 0 1 0 0.016 0.079 0 0 0 0;3.563 4.572 -.23 0.592 0.807 0.085 0.448 0.001 -.402 2.962 2.803 1 0.489 0.103 0.181 0 0 1 0 0.016 0.063 0 0 0 0;3.613 4.64 -.208 0.589 0.806 0.088 0.45 0.002 -.412 2.908 2.759 1 0.489 0.103 0.181 0 0 1 0 0.008 0.047 0 0 0 0;3.665 4.705 -.188 0.587 0.805 0.091 0.451 0.002 -.422 2.853 2.714 1 0.489 0.103 0.181 0 0 1 0 0.008 0.047 0 0 0 0;3.719 4.768 -.169 0.585 0.803 0.093 0.453 0.002 -.433 2.796 2.668 1 0.489 0.103 0.181 0 0 1 0 0.008 0.047 0 0 0 0;3.774 4.83 -.152 0.583 0.801 0.095 0.454 0.002 -.443 2.738 2.62 1 0.489 0.103 0.181 0 0 1 0 0.008 0.016 0 0 0 0;3.829 4.892 -.136 0.582 0.8 0.097 0.456 0.002 -.454 2.678 2.57 1 0.489 0.103 0.181 0 0 1 0 0 0.008 0 0 0 0;3.886 4.952 -.122 0.58 0.798 0.098 0.457 0.001 -.464 2.617 2.52 1 0.489 0.102 0.181 0 0 1 0 0.008 0 0 0 0 0;3.941 5.013 -.109 0.579 0.796 0.1 0.458 0.001 -.475 2.554 2.467 1 0.49 0.102 0.181 0 0 1 0 0 -.008 0 0 0 0;3.995 5.075 -.095 0.577 0.794 0.101 0.46 0.001 -.485 2.49 2.414 1 0.49 0.102 0.181 0 0 1 0 0 -.008 0 0 0 0;4.049 5.137 -.083 0.575 0.793 0.102 0.461 0 -.496 2.425 2.359 1 0.49 0.101 0.181 0 0 1 0 0 -.008 0 0 0 0;4.101 5.199 -.07 0.573 0.792 0.103 0.462 0 -.507 2.358 2.303 1 0.49 0.101 0.181 0 0 1 0 0 -.008 0 0 0 0;4.153 5.262 -.058 0.571 0.79 0.104 0.464 0 -.517 2.29 2.245 1 0.49 0.101 0.181 0 0 1 0 0 -.008 0 0 0 0
0.241 -.992 -.696 0.157 -.69 -.419 -.067 -.836 -.496 0.18 0.415 -.808 0.002 -.435 0 0 0 1 0 0 0 0 0 0 1;0.382 -.902 -.861 0.224 -.61 -.498 0.025 -.73 -.645 0.179 0.422 -.641 0.048 -.383 0 0 0 0 0 0 0 0 0 0 0;0.553 -.78 -.983 0.301 -.522 -.55 0.139 -.601 -.754 0.178 0.426 -.436 0.104 -.32 0 0 0 1 1 0 1 0 0 0 1;0.744 -.637 -1.054 0.38 -.43 -.575 0.265 -.459 -.818 0.177 0.429 -.206 0.166 -.25 0.03 0 0 1 1 0 1 0 0 0 1;0.948 -.483 -1.066 0.46 -.338 -.573 0.398 -.311 -.834 0.176 0.431 0.037 0.231 -.179 0.03 0 0 0 1 0 1 0 0 0 0;1.105 -.391 -1.049 0.519 -.274 -.553 0.483 -.223 -.817 0.174 0.432 0.205 0.275 -.133 0.03 0 0 0 1 -1 1 0 0 0 0;1.25 -.332 -1.008 0.569 -.23 -.521 0.555 -.159 -.786 0.171 0.43 0.346 0.313 -.1 0.03 0 0 0 1 -1 1 0 0 0 0;1.382 -.303 -.954 0.608 -.203 -.483 0.617 -.115 -.747 0.166 0.428 0.467 0.345 -.078 0.03 0 0 0 0 0 0 1 0 0 0;1.504 -.267 -.9 0.64 -.174 -.448 0.67 -.065 -.707 0.16 0.424 0.583 0.373 -.053 0.03 0 0 0 1 0 1 0 0 0 0;1.616 -.256 -.84 0.665 -.156 -.413 0.715 -.029 -.665 0.152 0.418 0.681 0.396 -.037 0.03 0 0 0 0 0 0 1 0 0 0;1.716 -.164 -.782 0.647 0.824 -.364 0.754 0.01 -.621 0.143 0.446 0.767 0.415 -.022 0.03 0 0 0 1 -1 1 -1 0 0 0;1.814 -.123 -.705 0.704 0.815 -.257 0.788 0.015 -.579 0.132 0.471 0.824 0.431 -.023 0.03 0 0 0 0 -1 0 1 0 0 0;1.908 -.088 -.622 0.753 0.796 -.145 0.816 0.022 -.54 0.12 0.495 0.871 0.444 -.024 0.03 0 0 0 0 -1 0 -1 0 0 0;1.999 -.082 -.531 0.792 0.766 -.064 0.84 0.009 -.505 0.107 0.518 0.902 0.455 -.034 0.03 0 0 0 1 -1 1 0 0 0 0;2.09 -.11 -.417 0.83 0.724 0.01 0.864 -.019 -.465 0.092 0.539 0.928 0.464 -.052 0.03 0 0 0 0 0 0 0 0 0 0;2.175 -.146 -.295 0.862 0.673 0.08 0.883 -.044 -.426 0.076 0.559 0.949 0.47 -.071 0.03 0 0 0 1 -1 1 0 0 0 0;2.258 -.154 -.13 0.87 0.622 0.13 0.907 -.047 -.356 0.059 0.577 0.969 0.478 -.084 0.03 0 0 0 1 -1 1 0 0 0 0;2.328 -.125 0.142 0.853 0.591 0.191 0.94 -.038 -.234 0.044 0.594 0.991 0.487 -.089 0.03 0 0 0 1 -1 1 0 0 0 0;2.367 -.113 0.412 0.843 0.535 0.191 0.952 -.021 -.076 0.035 0.609 1 0.49 -.099 0.03 0.25 1 1 1 0 1 0 0 0 0;2.407 -.154 0.551 0.85 0.461 0.164 0.952 -.021 0.015 0.032 0.623 1 0.486 -.118 0.03 0.25 1 1 1 0 1 0 0 0 0;2.47 -.238 0.562 0.871 0.369 0.132 0.949 -.029 0.029 0.032 0.635 1 0.479 -.143 0.03 0.25 1 1 1 0 1 0 0 0 0;2.528 -.352 0.565 0.889 0.262 0.116 0.946 -.039 0.026 0.033 0.646 1 0.469 -.172 0.03 0.25 1 1 1 0 1 0 0 0 0;2.579 -.491 0.569 0.901 0.143 0.102 0.942 -.047 0.022 0.033 0.656 1 0.457 -.204 0.03 0.25 1 1 1 0 1 0 0 0 0;2.619 -.649 0.573 0.906 0.016 0.089 0.938 -.054 0.019 0.034 0.664 1 0.441 -.236 0.03 0.25 1 1 1 0 1 0 0 0 0;2.649 -.819 0.577 0.902 -.108 0.075 0.933 -.062 0.018 0.034 0.67 1 0.423 -.267 0.03 0.25 1 1 0 0 0 0 0 0 0;2.688 -.942 0.581 0.894 -.198 0.061 0.931 -.06 0.017 0.034 0.676 1 0.408 -.289 0.03 0.25 1 1 0 0 0 0 0 0 0;2.738 -1.03 0.584 0.886 -.268 0.046 0.93 -.047 0.016 0.034 0.679 1 0.397 -.303 0.03 0.25 1 1 0 0 0 0 0 0 0;2.783 -1.13 0.587 0.887 -.347 0.032 0.921 -.03 0.016 0.034 0.682 1 0.385 -.319 0.03 0.25 1 0 1 -1 1 0 0 0 0;2.804 -1.285 0.588 0.881 -.438 0.017 0.909 -.03 0.015 0.034 0.682 1 0.366 -.341 0.03 0.25 1 0 1 -1 1 0 0 0 0;2.805 -1.473 0.587 0.867 -.538 0.003 0.897 -.036 0.015 0.034 0.682 1 0.342 -.365 0.03 0.25 1 1 0 0 0 0 0 0 0;2.817 -1.63 0.585 0.843 -.605 -.012 0.896 -.044 0.015 0.034 0.68 1 0.321 -.383 0.03 0.25 1 1 0 0 0 0 0 0 0;2.848 -1.747 0.583 0.827 -.66 -.027 0.895 -.037 0.015 0.034 0.676 1 0.306 -.396 0.03 0.25 1 1 0 0 0 0 0 0 0;2.892 -1.844 0.579 0.816 -.7 -.042 0.895 -.027 0.015 0.034 0.671 1 0.293 -.405 0.03 0.25 1 1 0 0 0 0 0 0 0;2.944 -1.928 0.575 0.808 -.727 -.056 0.894 -.019 0.015 0.034 0.665 1 0.281 -.413 0.03 0.25 1 1 0 0 0 0 0 0 0;3.001 -2.005 0.569 0.803 -.746 -.071 0.894 -.012 0.015 0.034 0.657 1 0.271 -.42 0.03 0.25 1 1 0 0 0 0 0 0 0;3.061 -2.078 0.562 0.798 -.757 -.085 0.894 -.008 0.015 0.034 0.648 1 0.261 -.427 0.03 0.25 1 1 0 0 0 0 0 0 0;3.013 -2.055 0.553 -1.64 1.25 -.124 0.894 -.005 0.015 0.034 0.638 1 0.251 -.433 0.03 0.25 1 1 0 0 0 0 0 0 0;2.874 -1.955 0.542 -1.637 1.247 -.139 0.894 -.003 0.015 0.034 0.627 1 0.241 -.438 0.03 0.25 1 1 0 0 0 0 0 0 0;2.736 -1.853 0.53 -1.636 1.244 -.153 0.894 -.002 0.015 0.034 0.615 1 0.23 -.444 0.03 0.25 1 1 1 0 1 0 0 1 0;2.564 -1.802 0.516 -1.631 1.248 -.167 0.909 0.001 0.015 0.034 0.602 1 0.211 -.453 0.027 0.25 1 1 1 0 1 0 0 1 0;2.358 -1.794 0.501 -1.601 1.279 -.181 0.925 -.012 0.015 0.034 0.587 1 0.182 -.466 0.024 0.25 1 1 1 0 1 0 0 1 0;2.136 -1.799 0.483 -1.556 1.314 -.195 0.939 -.026 0.016 0.034 0.57 1 0.146 -.478 0.022 0.25 1 1 1 0 1 0 0 1 0;1.907 -1.803 0.465 -1.501 1.344 -.208 0.952 -.039 0.016 0.034 0.553 1 0.105 -.489 0.019 0.25 1 1 1 0 1 0 0 1 0;1.675 -1.8 0.445 -1.439 1.368 -.221 0.965 -.049 0.016 0.034 0.533 1 0.062 -.496 0.016 0.25 1 1 1 0 1 0 0 1 0;1.468 -1.765 0.423 -1.389 1.394 -.234 0.978 -.064 0.016 0.034 0.513 1 0.022 -.5 0.013 0.25 1 1 -1 0 -1 1 0 1 0;1.346 -1.655 0.402 -1.406 1.373 -.248 0.993 -.049 0.017 0.034 0.491 1 0.006 -.5 0.011 0.25 1 1 -1 0 -1 1 0 1 0;1.266 -1.509 0.382 -1.462 1.329 -.263 1.01 -.019 0.017 0.034 0.467 1 0.003 -.5 0.008 0.25 1 1 0 -1 0 0 0 1 0;1.174 -1.372 0.36 -1.512 1.288 -.279 1.027 0.008 0.017 0.034 0.443 1 -.001 -.5 0.005 0.25 1 1 0 -1 0 0 0 1 0;1.062 -1.252 0.336 -1.549 1.278 -.294 1.043 0.013 0.018 0.034 0.416 1 -.011 -.5 0.002 0.25 1 1 0 -1 0 0 0 1 0;0.947 -1.132 0.311 -1.586 1.281 -.309 1.059 0.008 0.018 0.034 0.389 1 -.02 -.5 0 0.25 1 1 -1 0 -1 1 0 1 0;0.849 -.995 0.285 -1.628 1.262 -.324 1.057 0.017 0.018 0.034 0.359 1 -.019 -.5 0 0.25 1 1 -1 0 -1 1 0 1 0;0.755 -.853 0.258 -1.685 1.229 -.339 1.055 0.031 0.018 0.034 0.329 1 -.011 -.5 0 0.25 1 1 -1 0 -1 1 0 1 0;0.655 -.712 0.23 -1.75 1.192 -.354 1.052 0.045 0.018 0.034 0.297 1 0.001 -.5 0 0.25 1 1 -1 1 -1 -1 0 1 0;0.545 -.577 0.2 -1.818 1.153 -.369 1.048 0.055 0.018 0.034 0.264 1 0.015 -.5 0 0.25 1 1 -1 1 -1 -1 0 1 0;0.423 -.452 0.169 -1.886 1.113 -.384 1.043 0.063 0.018 0.034 0.229 1 0.03 -.499 0 0.25 1 1 -1 1 -1 -1 0 1 0;0.288 -.337 0.137 -1.954 1.069 -.4 1.037 0.068 0.017 0.034 0.193 1 0.047 -.498 0 0.25 1 1 -1 1 -1 -1 0 1 0;0.147 -.245 0.141 -1.93 0.84 0.183 1.031 0.072 0.017 0.034 0.2 1 0.064 -.496 0 0.25 1 1 -1 1 -1 -1 0 1 0;0.012 -.184 0.158 -1.32 -.663 0.707 0.966 0.139 -.022 0.033 0.226 1 0.087 -.492 0 0.25 1 0 -1 0 -1 -1 0 0 0;-.073 -.241 0.214 -1.241 -.647 0.66 0.943 0.125 0.002 0.033 0.294 1 0.118 -.486 0 0.25 1 0 -1 0 -1 -1 0 0 0;-.154 -.3 0.269 -1.18 -.616 0.64 0.923 0.108 0.008 0.033 0.36 1 0.144 -.479 0 0.25 1 0 -1 0 -1 -1 0 0 0;-.226 -.362 0.321 -1.129 -.591 0.622 0.909 0.096 0.012 0.034 0.424 1 0.167 -.471 0 0.25 1 0 -1 0 -1 0 0 0 1;-.289 -.429 0.373 -1.082 -.582 0.607 0.899 0.097 0.013 0.034 0.487 1 0.191 -.462 0 0.25 1 0 -1 0 -1 0 0 0 1;-.339 -.502 0.423 -1.031 -.586 0.592 0.888 0.11 0.014 0.034 0.549 1 0.218 -.45 0 0.25 1 0 -1 0 -1 0 0 0 1;-.374 -.582 0.472 -.974 -.6 0.578 0.873 0.133 0.014 0.034 0.609 1 0.246 -.435 0.03 0.25 1 1 -1 0 -1 0 0 0 0;-.392 -.668 0.521 -.912 -.603 0.564 0.856 0.152 0.014 0.034 0.667 1 0.276 -.417 0.03 0.25 1 1 -1 0 -1 0 0 0 0;-.394 -.755 0.568 -.847 -.59 0.55 0.837 0.162 0.014 0.034 0.724 1 0.307 -.394 0.03 0.25 1 1 -1 0 -1 0 0 0 0;-.379 -.841 0.615 -.782 -.561 0.536 0.816 0.164 0.014 0.034 0.78 1 0.338 -.369 0.03 0.25 1 1 -1 0 -1 0 0 0 0;-.35 -.922 0.66 -.721 -.519 0.522 0.796 0.159 0.013 0.034 0.834 1 0.367 -.34 0.03 0.25 1 0 -1 -1 -1 -1 0 0 0;-.297 -1.002 0.705 -.642 -.486 0.508 0.76 0.165 0.013 0.034 0.886 1 0.396 -.305 0.03 0.25 1 0 -1 -1 -1 -1 0 0 0;-.24 -1.065 0.748 -.579 -.424 0.495 0.732 0.149 0.012 0.034 0.937 1 0.421 -.27 0.03 0.25 1 0 -1 -1 -1 -1 0 0 0;-.177 -1.116 0.791 -.524 -.356 0.481 0.706 0.13 0.012 0.034 0.987 1 0.442 -.234 0.03 0.25 1 0 -1 -1 -1 -1 0 0 0;-.111 -1.154 0.832 -.478 -.287 0.466 0.683 0.109 0.011 0.034 1.035 1 0.459 -.198 0.03 0.25 1 0 -1 -1 -1 -1 0 0 0;-.044 -1.18 0.872 -.44 -.22 0.452 0.662 0.089 0.011 0.034 1.081 1 0.473 -.161 0.03 0.25 1 0 -1 -1 -1 -1 0 0 0;0.023 -1.194 0.911 -.408 -.16 0.438 0.643 0.073 0.011 0.034 1.126 1 0.484 -.125 0.03 0.25 1 0 -1 0 -1 -1 0 0 0;0.089 -1.198 0.948 -.381 -.107 0.423 0.626 0.061 0.011 0.034 1.17 1 0.492 -.088 0.03 0.25 1 0 -1 0 -1 -1 0 0 0;0.155 -1.193 0.984 -.359 -.058 0.409 0.61 0.053 0.01 0.034 1.212 1 0.497 -.05 0.03 0.25 1 0 -1 0 -1 -1 0 0 0;0.22 -1.179 1.019 -.341 -.013 0.394 0.594 0.046 0.01 0.034 1.252 1 0.5 -.012 0.03 0.25 1 0 -1 0 -1 -1 0 0 0;0.284 -1.157 1.053 -.327 0.029 0.38 0.579 0.042 0.01 0.034 1.291 1 0.499 0.026 0.03 0.25 1 0 -1 0 -1 -1 0 0 0;0.346 -1.126 1.085 -.316 0.069 0.365 0.565 0.038 0.01 0.034 1.329 1 0.496 0.065 0.03 0.25 1 0 -1 0 -1 -1 0 0 0;0.406 -1.088 1.116 -.307 0.107 0.35 0.551 0.035 0.009 0.034 1.365 1 0.489 0.105 0.03 0.25 1 0 -1 0 -1 -1 0 0 0;0.462 -1.042 1.146 -.302 0.143 0.336 0.537 0.032 0.009 0.034 1.4 1 0.479 0.144 0.03 0.25 1 0 -1 0 -1 -1 0 0 0;0.515 -.989 1.174 -.299 0.177 0.321 0.523 0.03 0.009 0.034 1.433 1 0.465 0.183 0.03 0.25 1 0 -1 0 -1 -1 0 0 0;0.563 -.93 1.202 -.298 0.21 0.306 0.509 0.027 0.009 0.034 1.464 1 0.448 0.222 0.03 0.25 1 0 -1 0 -1 0 0 0 0;0.607 -.865 1.227 -.3 0.241 0.291 0.496 0.025 0.008 0.034 1.495 1 0.427 0.259 0.03 0.25 1 0 -1 0 -1 0 0 0 0;0.644 -.794 1.252 -.304 0.27 0.276 0.482 0.023 0.008 0.034 1.523 1 0.403 0.296 0.03 0.25 1 0 -1 0 -1 0 0 0 0;0.676 -.718 1.275 -.311 0.297 0.262 0.469 0.021 0.008 0.034 1.551 1 0.375 0.33 0.03 0.25 1 0 -1 0 -1 -1 0 0 0;0.701 -.638 1.297 -.319 0.323 0.247 0.456 0.019 0.008 0.034 1.576 1 0.344 0.363 0.03 0.25 1 0 -1 0 -1 -1 0 0 0;0.719 -.554 1.318 -.328 0.346 0.232 0.443 0.018 0.007 0.034 1.601 1 0.309 0.393 0.03 0.25 1 0 -1 0 -1 -1 0 0 0;0.727 -.473 1.337 -.353 0.353 0.217 0.441 0.025 0.007 0.034 1.623 1 0.274 0.418 0.03 0.25 1 1 0 0 0 0 0 0 0;0.714 -.414 1.354 -.382 0.36 0.202 0.452 0.027 0.008 0.034 1.645 1 0.249 0.434 0.03 0.25 1 1 0 0 0 0 0 0 0;0.69 -.366 1.371 -.405 0.371 0.187 0.462 0.021 0.008 0.034 1.665 1 0.23 0.444 0.03 0.25 1 1 1 0 1 0 0 0 0;0.652 -.343 1.385 -.41 0.362 0.172 0.47 0.027 0.008 0.034 1.683 1 0.226 0.446 0.03 0.25 1 1 1 0 1 0 0 0 0;0.603 -.34 1.399 -.406 0.363 0.157 0.478 0.018 0.008 0.034 1.7 1 0.234 0.442 0.03 0.25 1 1 1 0 1 0 0 0 0;0.553 -.34 1.411 -.399 0.376 0.143 0.488 -.001 0.008 0.034 1.716 1 0.247 0.435 0.03 0.25 1 1 0 0 0 0 0 0 0;0.51 -.325 1.422 -.402 0.382 0.128 0.498 -.012 0.008 0.034 1.73 1 0.249 0.434 0.03 0.25 1 1 0 0 0 0 0 0 0;0.471 -.301 1.431 -.409 0.378 0.114 0.507 -.012 0.008 0.034 1.742 1 0.245 0.436 0.03 0.25 1 1 0 0 0 0 0 0 0;0.434 -.274 1.44 -.418 0.372 0.099 0.516 -.009 0.009 0.034 1.753 1 0.237 0.44 0.03 0.25 1 1 0 0 0 0 0 0 0;0.397 -.246 1.448 -.428 0.366 0.084 0.525 -.006 0.009 0.034 1.763 1 0.228 0.445 0.03 0.25 1 1 0 0 0 0 0 0 0;0.359 -.22 1.454 -.433 0.35 0.07 0.531 0.004 0.009 0.034 1.771 1 0.22 0.449 0.03 0.25 1 1 1 0 1 0 0 0 0;0.315 -.205 1.459 -.427 0.336 0.055 0.537 0.006 0.009 0.034 1.778 1 0.225 0.446 0.03 0.25 1 1 1 0 1 0 0 0 0;0.269 -.195 1.462 -.416 0.328 0.041 0.543 -.001 0.009 0.034 1.783 1 0.237 0.44 0.03 0.25 1 1 1 0 1 0 0 0 0;0.222 -.186 1.465 -.392 0.317 0.027 0.54 -.009 0.009 0.034 1.787 1 0.253 0.431 0.03 0.25 1 0 1 0 1 -1 0 0 0;0.179 -.176 1.466 -.356 0.301 0.013 0.528 -.014 0.009 0.034 1.79 1 0.271 0.42 0.03 0.25 1 0 1 0 1 -1 0 0 0;0.138 -.166 1.466 -.321 0.28 -.001 0.516 -.018 0.009 0.034 1.791 1 0.289 0.408 0.03 0.25 1 0 1 0 1 -1 0 0 0;0.103 -.154 1.465 -.254 0.256 -.014 0.479 -.02 0.008 0.034 1.79 1 0.308 0.394 0.03 0.25 1 -1 1 0 1 0 0 0 0;0.076 -.142 1.463 -.157 0.227 -.027 0.417 -.018 0.007 0.034 1.788 1 0.325 0.38 0.03 0.25 1 -1 1 0 1 0 0 0 0;0.059 -.131 1.46 -.061 0.195 -.04 0.354 -.014 0.006 0.034 1.785 1 0.341 0.366 0.03 0.25 1 -1 1 0 1 0 0 0 0;0.05 -.12 1.443 -.032 0.182 -.256 0.338 -.019 0.158 0.049 1.78 1 0.353 0.354 0.03 0.25 1 0 0 1 0 0 1 0 1;0.043 -.108 1.421 -.027 0.175 -.281 0.338 -.025 0.166 0.07 1.774 1 0.359 0.348 0.03 0.25 0 0 0 1 0 0 1 0 1;0.05 -.096 1.395 -.025 0.176 -.313 0.338 -.035 0.176 0.093 1.766 1 0.363 0.344 0.03 0.25 0 0 0 1 0 0 1 0 1;0.077 -.084 1.366 -.027 0.177 -.345 0.341 -.045 0.182 0.117 1.757 1 0.366 0.34 0.03 0.25 0 0 0 1 0 0 1 0 1;0.121 -.073 1.332 -.036 0.178 -.376 0.347 -.054 0.183 0.143 1.747 0.999 0.369 0.337 0.03 0.25 0 0 0 1 0 0 1 0 1;0.181 -.063 1.292 -.052 0.179 -.382 0.353 -.063 0.161 0.169 1.735 0.995 0.369 0.335 0.03 0.25 0 0 0 1 0 0 0 0 0;0.246 -.053 1.236 -.078 0.181 -.572 0.364 -.071 0.276 0.209 1.721 0.988 0.368 0.334 0.03 0 0 0 0 0 0 0 1 0 0;0.304 -.045 1.174 -.105 0.183 -.567 0.375 -.08 0.245 0.252 1.706 0.978 0.366 0.332 0.03 0 0 0 1 1 1 0 0 0 0;0.369 -.041 1.104 -.138 0.187 -.558 0.385 -.092 0.208 0.294 1.69 0.961 0.364 0.329 0.03 0 0 0 0 1 0 0 0 0 0;0.442 -.037 1.025 -.177 0.192 -.545 0.394 -.103 0.166 0.334 1.672 0.936 0.359 0.326 0.03 0 0 0 0 1 0 0 0 0 0;0.514 -.035 0.937 -.221 0.198 -.526 0.4 -.114 0.12 0.373 1.653 0.9 0.349 0.324 0.03 0 0 0 0 0 0 0 0 0 0;0.568 -.033 0.848 -.259 0.204 -.506 0.399 -.124 0.077 0.41 1.633 0.861 0.338 0.323 0.03 0 0 -1 1 0 1 0 0 0 0;0.605 -.035 0.762 -.289 0.214 -.484 0.393 -.137 0.038 0.446 1.611 0.82 0.329 0.32 0.03 0 0 1 0 0 0 0 0 0 1;0.628 -.038 0.68 -.316 0.224 -.463 0.384 -.149 0.002 0.48 1.587 0.778 0.32 0.318 0.03 0 0 1 0 0 0 0 0 0 1;0.64 -.04 0.602 -.339 0.235 -.442 0.372 -.16 -.03 0.513 1.563 0.738 0.311 0.316 0.03 0 0 1 0 0 0 0 0 0 1;0.642 -.039 0.53 -.363 0.245 -.422 0.363 -.17 -.059 0.545 1.536 0.699 0.302 0.316 0.029 0 0 1 0 0 0 0 0 1 0;0.634 -.037 0.463 -.401 0.256 -.401 0.364 -.179 -.085 0.576 1.509 0.662 0.294 0.317 0.027 0 0 1 1 0 1 0 0 1 1;0.618 -.037 0.401 -.434 0.271 -.381 0.362 -.19 -.109 0.608 1.48 0.627 0.29 0.317 0.024 0 0 1 0 0 0 0 0 1 0;0.595 -.036 0.344 -.463 0.288 -.361 0.359 -.201 -.131 0.641 1.449 0.594 0.286 0.316 0.021 0 0 1 1 0 1 0 0 1 1;0.566 -.037 0.292 -.486 0.309 -.342 0.354 -.215 -.151 0.673 1.417 0.564 0.287 0.314 0.018 0 0 1 1 0 1 0 0 1 0;0.532 -.04 0.245 -.504 0.336 -.324 0.345 -.231 -.17 0.707 1.384 0.537 0.292 0.309 0.015 0 0 1 1 0 1 0 0 1 0;0.493 -.044 0.202 -.515 0.37 -.307 0.333 -.25 -.186 0.74 1.349 0.511 0.301 0.301 0.013 0 0 1 1 0 1 0 0 1 0;0.452 -.047 0.163 -.518 0.409 -.291 0.317 -.27 -.202 0.774 1.313 0.488 0.313 0.289 0.01 0 0 1 1 1 1 0 0 1 0;0.41 -.048 0.123 -.516 0.453 -.269 0.294 -.292 -.219 0.808 1.276 0.457 0.326 0.273 0.007 0 0 1 1 0 1 0 0 1 0;0.368 -.045 0.084 -.505 0.502 -.246 0.265 -.313 -.236 0.843 1.237 0.425 0.34 0.253 0.004 0 0 1 1 0 1 0 0 1 1;0.324 -.037 0.051 -.482 0.554 -.226 0.231 -.333 -.25 0.878 1.196 0.397 0.357 0.228 0.002 0 0 1 1 0 1 0 0 1 0;0.283 -.024 0.022 -.441 0.607 -.209 0.189 -.351 -.262 0.913 1.155 0.373 0.375 0.196 0 0 0 0 1 0 1 1 0 0 0;0.294 -.022 -.003 0.519 0.562 -.219 0.074 -.328 -.288 0.942 1.145 0.331 0.399 0.156 0 0 0 1 1 0 1 0 0 0 1;0.336 -.032 -.03 0.602 0.475 -.209 0.007 -.312 -.308 0.968 1.147 0.28 0.421 0.106 0 0 0 0 0 0 0 0 0 0 0;0.381 -.056 -.058 0.668 0.375 -.206 -.054 -.285 -.322 0.992 1.147 0.237 0.436 0.049 0 0 0 1 1 0 1 0 0 0 0;0.424 -.096 -.086 0.717 0.263 -.209 -.108 -.25 -.331 1.015 1.146 0.201 0.443 -.013 0 0 0 1 0 0 0 0 0 0 0;0.463 -.151 -.116 0.745 0.146 -.217 -.152 -.208 -.337 1.037 1.143 0.173 0.44 -.078 0 0 0 1 0 0 0 0 0 0 0;0.494 -.216 -.147 0.753 0.032 -.227 -.184 -.162 -.341 1.057 1.139 0.153 0.428 -.14 0 0 0 1 0 0 0 0 0 1 0;0.517 -.29 -.18 0.744 -.074 -.239 -.206 -.116 -.342 1.076 1.133 0.138 0.408 -.198 0 0 0 1 0 0 0 0 0 1 0;0.529 -.369 -.213 0.722 -.171 -.251 -.218 -.071 -.342 1.093 1.126 0.129 0.382 -.251 0 0 0 1 0 0 0 -1 0 1 0;0.531 -.459 -.237 0.688 -.266 -.257 -.222 -.037 -.34 1.109 1.117 0.145 0.351 -.303 0 0 0 1 0 0 0 0 0 1 0;0.522 -.555 -.252 0.646 -.353 -.257 -.221 -.01 -.339 1.123 1.107 0.17 0.316 -.35 0 0 0 1 -1 0 -1 -1 0 1 0;0.503 -.658 -.251 0.597 -.434 -.244 -.216 0.006 -.338 1.136 1.096 0.208 0.279 -.393 0 0 0 1 -1 0 -1 -1 0 1 0;0.475 -.766 -.218 0.544 -.51 -.212 -.209 0.007 -.339 1.147 1.083 0.26 0.242 -.429 0 0 0 1 0 1 0 0 0 1 0;0.437 -.871 -.176 0.487 -.575 -.176 -.204 0.004 -.339 1.156 1.069 0.313 0.205 -.455 0 0 0 1 -1 1 -1 0 0 1 0;0.391 -.968 -.139 0.429 -.625 -.148 -.204 0.002 -.337 1.164 1.053 0.365 0.17 -.47 0 0 0 1 -1 0 -1 1 0 1 0;0.342 -1.054 -.13 0.373 -.66 -.14 -.205 0.01 -.334 1.171 1.036 0.406 0.141 -.478 0 0 0 1 0 -1 0 -1 0 1 0;0.282 -1.129 -.186 0.316 -.681 -.167 -.193 0.041 -.337 1.175 1.018 0.401 0.109 -.487 0 0 0 1 -1 0 -1 1 0 1 0
0.608 -.472 0.137 -.702 0.075 -.012 0.584 0.052 0.01 0.034 0.186 1 -.311 -.391 0.03 0.25 1 1 1 0 1 0 0 0 0;0.532 -.485 0.136 -.704 0.118 -.012 0.59 0.017 0.01 0.034 0.186 1 -.327 -.378 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.474 -.472 0.135 -.708 0.153 -.012 0.592 -.009 0.01 0.034 0.186 1 -.327 -.378 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.431 -.443 0.134 -.718 0.154 -.012 0.596 -.008 0.01 0.034 0.186 1 -.316 -.388 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.393 -.408 0.133 -.732 0.146 -.012 0.6 0.002 0.01 0.034 0.186 1 -.296 -.403 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.356 -.372 0.133 -.746 0.137 -.012 0.604 0.011 0.01 0.034 0.186 1 -.272 -.42 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.318 -.337 0.132 -.761 0.13 -.013 0.607 0.019 0.01 0.034 0.186 1 -.244 -.437 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.278 -.304 0.131 -.775 0.125 -.013 0.609 0.025 0.01 0.034 0.186 1 -.213 -.452 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.234 -.273 0.131 -.789 0.121 -.013 0.61 0.029 0.01 0.034 0.186 1 -.181 -.466 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.188 -.246 0.13 -.803 0.119 -.013 0.611 0.032 0.01 0.034 0.186 1 -.147 -.478 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.139 -.223 0.129 -.816 0.116 -.014 0.612 0.035 0.01 0.034 0.186 1 -.112 -.487 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.087 -.204 0.128 -.83 0.114 -.014 0.612 0.036 0.01 0.034 0.186 1 -.076 -.494 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.068 -.229 0.142 -.397 -.494 0.189 0.584 0.05 0.004 0.033 0.203 1 -.036 -.499 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.056 -.263 0.157 -.363 -.455 0.168 0.584 0.046 0.01 0.033 0.221 1 0.003 -.5 0.03 0.25 1 1 -1 0 -1 0 0 0 1;0.051 -.294 0.171 -.33 -.421 0.153 0.583 0.048 0.011 0.034 0.238 1 0.043 -.498 0.03 0.25 1 1 -1 0 -1 0 0 0 1;0.052 -.322 0.184 -.298 -.393 0.14 0.58 0.058 0.011 0.034 0.253 1 0.085 -.493 0.03 0.25 1 1 -1 0 -1 0 0 0 1;0.06 -.348 0.195 -.253 -.363 0.127 0.567 0.07 0.01 0.034 0.267 1 0.127 -.483 0.03 0.25 1 0 -1 -1 -1 0 0 0 0;0.075 -.369 0.206 -.207 -.321 0.113 0.549 0.075 0.01 0.034 0.279 1 0.17 -.47 0.03 0.25 1 0 -1 -1 -1 0 0 0 0;0.095 -.385 0.215 -.164 -.269 0.1 0.531 0.074 0.009 0.034 0.29 1 0.211 -.453 0.03 0.25 1 0 -1 -1 -1 0 0 0 0;0.119 -.394 0.223 -.137 -.21 0.086 0.52 0.069 0.009 0.034 0.3 1 0.25 -.433 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.145 -.395 0.23 -.127 -.148 0.072 0.519 0.062 0.009 0.034 0.307 1 0.288 -.409 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.17 -.389 0.236 -.123 -.086 0.057 0.518 0.054 0.009 0.034 0.314 1 0.323 -.382 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.194 -.376 0.241 -.126 -.025 0.043 0.519 0.047 0.009 0.034 0.319 1 0.354 -.353 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.215 -.357 0.244 -.134 0.032 0.028 0.521 0.041 0.009 0.034 0.323 1 0.382 -.322 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.233 -.332 0.246 -.147 0.085 0.013 0.524 0.036 0.009 0.034 0.325 1 0.407 -.29 0.03 0.25 1 1 -1 0 -1 0 0 0 0;0.246 -.302 0.247 -.165 0.134 -.001 0.527 0.034 0.009 0.034 0.325 1 0.429 -.256 0.03 0.25 1 1 -1 0 -1 0 0 1 0;0.254 -.268 0.246 -.207 0.178 -.016 0.546 0.033 0.009 0.034 0.325 1 0.448 -.221 0.027 0.25 1 1 -1 0 -1 0 0 1 0;0.255 -.229 0.245 -.253 0.219 -.031 0.565 0.033 0.009 0.034 0.322 1 0.464 -.185 0.024 0.25 1 1 -1 0 -1 0 0 1 0;0.248 -.188 0.241 -.3 0.257 -.047 0.584 0.034 0.01 0.034 0.319 1 0.478 -.148 0.022 0.25 1 1 0 0 0 -1 0 1 0;0.231 -.152 0.237 -.346 0.27 -.062 0.604 0.044 0.01 0.034 0.314 1 0.485 -.121 0.019 0.25 1 1 0 0 0 -1 0 1 0;0.204 -.121 0.231 -.386 0.293 -.077 0.625 0.038 0.01 0.034 0.307 1 0.489 -.106 0.016 0.25 1 1 0 0 0 -1 0 1 0;0.173 -.091 0.224 -.42 0.315 -.092 0.646 0.028 0.011 0.034 0.299 1 0.49 -.097 0.013 0.25 1 0 0 -1 0 -1 1 0 1;0.137 -.065 0.207 -.025 -.059 0.138 0.63 0.04 0.148 0.053 0.295 0.999 0.49 -.096 0.013 0.25 1 0 0 -1 0 -1 1 0 1;0.12 -.062 0.228 -.035 -.035 0.112 0.62 0.023 0.196 0.071 0.325 0.994 0.487 -.102 0.013 0.25 0 0 0 -1 0 -1 1 0 1;0.1 -.055 0.246 -.043 -.029 0.082 0.607 0.026 0.247 0.09 0.353 0.982 0.481 -.104 0.013 0.25 0 0 1 -1 1 1 0 0 0;0.058 -.024 0.26 -.274 0.311 -.045 0.745 -.212 0.392 0.108 0.38 0.948 0.466 -.1 0.013 0 0 0 0 -1 0 -1 1 0 1;-.007 0.049 0.254 -.255 0.296 -.146 0.67 -.134 0.533 0.125 0.406 0.843 0.433 -.067 0.013 0 0 -1 0 0 0 0 0 0 0;-.066 0.115 0.217 -.222 0.261 -.237 0.577 -.033 0.642 0.141 0.43 0.689 0.387 -.017 0.013 0 0 -1 0 0 0 0 0 0 0;-.11 0.168 0.177 -.197 0.42 0.18 0.489 0.052 0.68 0.154 0.465 0.532 0.34 0.031 0.013 0 0 -1 -1 0 -1 0 0 0 0;-.154 0.231 0.13 -.218 0.441 0.068 0.375 0.17 0.729 0.165 0.521 0.312 0.274 0.1 0.013 0 0 0 0 0 0 0 1 0 0;-.191 0.289 0.053 -.232 0.467 -.042 0.269 0.284 0.726 0.169 0.576 0.065 0.204 0.179 0.013 0 0 0 0 0 0 -1 1 0 1;-.207 0.329 -.04 -.152 0.432 -.117 0.125 0.417 0.665 0.177 0.63 -.167 0.144 0.254 0.013 0 0 0 0 0 0 0 1 0 0;-.201 0.348 -.15 -.122 0.401 -.217 0.032 0.526 0.595 0.186 0.682 -.399 0.083 0.325 0.013 0 0 -1 1 0 1 0 0 0 1;-.173 0.343 -.266 -.076 0.353 -.303 -.047 0.619 0.494 0.195 0.732 -.609 0.029 0.387 0.013 0 0 0 0 -1 0 0 1 0 1;-.124 0.311 -.378 -.02 0.29 -.37 -.11 0.693 0.369 0.202 0.781 -.782 -.015 0.438 0.013 0 0 0 0 -1 0 0 1 0 1;-.053 0.254 -.478 0.045 0.217 -.414 -.154 0.744 0.225 0.208 0.828 -.909 -.047 0.474 0.013 0 0 0 0 -1 0 0 0 0 0;0.039 0.175 -.554 0.115 0.138 -.433 -.175 0.769 0.07 0.212 0.874 -.981 -.063 0.493 0.013 0 0 0 0 -1 0 0 0 0 0;0.146 0.077 -.598 0.185 0.058 -.426 -.173 0.767 -.089 0.215 0.919 -.995 -.063 0.494 0.013 0 0 0 0 -1 0 0 0 0 0;0.263 -.032 -.604 0.253 -.018 -.393 -.145 0.739 -.242 0.216 0.961 -.95 -.046 0.476 0.013 0 0 0 1 -1 1 0 0 0 0;0.382 -.146 -.565 0.312 -.087 -.336 -.091 0.687 -.383 0.216 1.003 -.849 -.012 0.442 0.013 0 0 0 1 -1 1 0 0 0 0;0.494 -.255 -.482 0.355 -.139 -.251 -.013 0.607 -.507 0.215 1.043 -.697 0.037 0.393 0.013 0 0 0 1 -1 1 0 0 0 0;0.59 -.35 -.354 0.379 -.171 -.153 0.083 0.505 -.603 0.214 1.081 -.503 0.096 0.331 0.013 0 0 0 1 -1 1 0 0 0 0;0.663 -.421 -.189 0.386 -.184 -.051 0.192 0.388 -.662 0.213 1.118 -.28 0.161 0.26 0.013 0 0 0 1 0 1 0 0 0 0;0.707 -.459 0.004 0.375 -.176 0.048 0.305 0.264 -.681 0.212 1.154 -.041 0.229 0.186 0.013 0 0 1 0 0 0 0 0 0 1;0.718 -.455 0.212 0.349 -.149 0.136 0.416 0.14 -.659 0.211 1.188 0.201 0.295 0.113 0.013 0 0 1 0 0 0 0 0 0 1;0.708 -.426 0.38 0.323 -.123 0.198 0.495 0.057 -.616 0.209 1.22 0.381 0.343 0.06 0.013 0 0 1 0 0 0 0 0 0 0;0.685 -.387 0.518 0.296 -.099 0.244 0.554 0 -.568 0.207 1.252 0.515 0.38 0.023 0.013 0 0 1 0 0 0 0 0 0 0;0.653 -.339 0.638 0.268 -.074 0.28 0.603 -.043 -.516 0.202 1.281 0.623 0.41 -.005 0.013 0 0 1 -1 0 -1 0 0 0 0;0.615 -.285 0.744 0.24 -.049 0.308 0.644 -.069 -.463 0.197 1.309 0.708 0.434 -.022 0.013 0 0 1 0 0 0 0 0 0 0;0.573 -.23 0.835 0.213 -.025 0.329 0.677 -.086 -.413 0.19 1.336 0.774 0.453 -.033 0.013 0 0 1 0 0 0 0 0 0 0;0.528 -.177 0.915 0.186 -.004 0.344 0.704 -.097 -.367 0.181 1.361 0.825 0.467 -.04 0.013 0 0 1 0 0 0 0 0 0 0;0.481 -.127 0.985 0.16 0.014 0.356 0.726 -.103 -.324 0.172 1.385 0.864 0.478 -.043 0.013 0 0 1 0 0 0 0 0 0 0;0.433 -.08 1.046 0.135 0.03 0.364 0.744 -.106 -.285 0.16 1.407 0.893 0.486 -.045 0.013 0 0 1 0 0 0 0 0 0 0;0.385 -.037 1.101 0.113 0.044 0.369 0.759 -.106 -.25 0.148 1.428 0.915 0.491 -.044 0.013 0 0 1 0 0 0 0 0 0 0;0.338 0.003 1.15 0.091 0.055 0.373 0.771 -.104 -.219 0.134 1.447 0.931 0.495 -.043 0.013 0 0 1 0 0 0 0 0 0 0;0.293 0.04 1.195 0.072 0.065 0.375 0.782 -.101 -.192 0.118 1.465 0.942 0.497 -.04 0.013 0 0 1 0 0 0 0 0 0 0;0.248 0.073 1.236 0.054 0.074 0.375 0.79 -.097 -.168 0.101 1.481 0.949 0.498 -.038 0.013 0 0 1 1 0 1 0 0 0 0;0.206 0.101 1.274 0.037 0.081 0.376 0.797 -.099 -.148 0.083 1.496 0.954 0.498 -.039 0.013 0 0 1 0 0 0 0 0 0 0;0.176 0.145 1.306 0.028 0.076 0.361 0.8 -.094 -.125 0.063 1.51 0.961 0.498 -.041 0.013 0 0 1 1 0 1 0 0 0 0;0.186 0.287 1.31 0.035 0.084 0.299 0.794 -.098 -.087 0.045 1.522 0.984 0.497 -.048 0.013 0 1 1 1 0 1 0 0 0 0;0.251 0.428 1.282 0.053 0.054 0.187 0.783 -.092 -.04 0.034 1.532 0.998 0.496 -.064 0.013 0.25 1 1 0 0 0 0 0 0 0;0.293 0.484 1.265 0.058 0 0.094 0.779 -.071 0.007 0.031 1.542 1 0.494 -.079 0.013 0.25 1 1 0 0 0 0 0 0 0;0.309 0.477 1.27 0.057 -.055 0.061 0.778 -.046 0.019 0.032 1.549 1 0.492 -.089 0.013 0.25 1 1 0 0 0 0 0 0 0;0.319 0.466 1.274 0.055 -.091 0.048 0.777 -.029 0.019 0.033 1.555 1 0.491 -.096 0.013 0.25 1 1 1 0 1 0 0 0 0;0.335 0.447 1.278 0.054 -.14 0.037 0.775 -.014 0.017 0.033 1.56 1 0.488 -.11 0.013 0.25 1 1 1 0 1 0 0 0 0;0.358 0.417 1.281 0.048 -.185 0.025 0.772 -.017 0.015 0.034 1.563 1 0.482 -.133 0.013 0.25 1 1 1 0 1 0 0 0 0;0.383 0.378 1.283 0.037 -.233 0.012 0.77 -.024 0.014 0.034 1.565 1 0.474 -.16 0.013 0.25 1 1 0 0 0 0 0 0 0;0.4 0.34 1.283 0.027 -.26 -.002 0.769 -.036 0.013 0.034 1.566 1 0.466 -.18 0.013 0.25 1 1 0 0 0 0 0 0 0;0.409 0.307 1.282 0.019 -.29 -.016 0.768 -.031 0.013 0.034 1.565 1 0.461 -.193 0.013 0.25 1 1 0 0 0 0 0 0 0;0.414 0.276 1.28 0.015 -.314 -.03 0.767 -.023 0.013 0.034 1.562 1 0.458 -.201 0.013 0.25 1 1 0 0 0 0 0 0 0;0.417 0.245 1.277 0.011 -.332 -.045 0.767 -.016 0.013 0.034 1.558 1 0.455 -.206 0.013 0.25 1 1 0 0 0 0 0 0 0;0.419 0.215 1.273 0.009 -.343 -.059 0.767 -.01 0.013 0.034 1.553 1 0.453 -.211 0.013 0.25 1 1 0 0 0 0 0 0 0;0.421 0.185 1.267 0.007 -.351 -.073 0.767 -.007 0.013 0.034 1.546 1 0.452 -.214 0.013 0.25 1 1 0 0 0 0 0 0 0;0.421 0.154 1.26 0.005 -.356 -.088 0.767 -.004 0.013 0.034 1.538 1 0.45 -.217 0.013 0.25 1 1 0 0 0 0 0 0 0;0.422 0.124 1.252 0.004 -.359 -.102 0.767 -.003 0.013 0.034 1.528 1 0.449 -.22 0.013 0.25 1 1 0 0 0 0 0 0 0;0.422 0.094 1.243 0.003 -.36 -.116 0.767 -.002 0.013 0.034 1.517 1 0.448 -.223 0.013 0.25 1 1 -1 0 -1 -1 0 1 0;0.42 0.074 1.233 -.011 -.335 -.131 0.782 -.005 0.013 0.034 1.504 1 0.451 -.216 0.011 0.25 1 1 -1 0 -1 -1 0 1 0;0.416 0.065 1.221 -.019 -.307 -.145 0.797 0.006 0.013 0.034 1.491 1 0.458 -.2 0.008 0.25 1 1 -1 0 -1 -1 0 1 0;0.411 0.063 1.208 -.025 -.27 -.16 0.812 0.019 0.014 0.034 1.475 1 0.467 -.179 0.005 0.25 1 1 0 0 0 -1 0 1 0;0.405 0.058 1.194 -.038 -.249 -.174 0.827 0.033 0.014 0.034 1.458 1 0.473 -.163 0.032 0.25 1 1 0 0 0 -1 0 1 0;0.4 0.048 1.179 -.056 -.222 -.189 0.843 0.03 0.014 0.034 1.44 1 0.475 -.155 0.029 0.25 1 1 0 0 0 -1 0 1 0;0.394 0.036 1.162 -.076 -.199 -.203 0.86 0.023 0.014 0.034 1.42 1 0.476 -.151 0.027 0.25 1 1 0 0 0 -1 0 1 0;0.386 0.024 1.144 -.089 -.181 -.218 0.87 0.016 0.015 0.034 1.399 1 0.477 -.15 0.025 0.25 1 0 0 0 0 1 0 0 0;0.379 0.011 1.125 -.077 -.169 -.232 0.861 0.011 0.015 0.034 1.377 1 0.477 -.15 0.025 0.25 1 0 0 0 0 1 0 0 0;0.373 -.001 1.105 -.066 -.161 -.246 0.852 0.007 0.014 0.034 1.353 1 0.477 -.151 0.025 0.25 1 0 0 0 0 1 0 0 0;0.369 -.014 1.084 -.055 -.156 -.26 0.843 0.004 0.014 0.034 1.327 1 0.476 -.152 0.025 0.25 1 0 0 0 0 1 0 0 0;0.365 -.026 1.062 -.044 -.152 -.274 0.835 0.003 0.014 0.034 1.301 1 0.476 -.154 0.025 0.25 1 0 0 0 0 1 0 0 0;0.361 -.038 1.038 -.033 -.15 -.288 0.826 0.002 0.014 0.034 1.272 1 0.475 -.155 0.025 0.25 1 0 0 0 0 1 0 0 0;0.359 -.051 1.013 -.028 -.148 -.302 0.821 0.001 0.014 0.034 1.243 1 0.474 -.157 0.025 0.25 1 1 0 0 0 0 0 0 0;0.357 -.063 0.987 -.029 -.148 -.316 0.821 0.001 0.014 0.034 1.212 1 0.474 -.16 0.025 0.25 1 1 0 0 0 0 0 0 0;0.354 -.075 0.96 -.03 -.147 -.33 0.821 0 0.014 0.034 1.179 1 0.473 -.162 0.025 0.25 1 1 0 0 0 0 0 0 0;0.352 -.082 0.932 -.044 -.127 -.344 0.833 -.004 0.014 0.034 1.145 1 0.474 -.158 0.023 0.25 1 1 -1 1 -1 1 0 1 0;0.351 -.078 0.903 -.061 -.102 -.359 0.848 0.005 0.014 0.034 1.11 1 0.479 -.144 0.02 0.25 1 1 -1 1 -1 1 0 1 0;0.348 -.068 0.872 -.078 -.068 -.373 0.863 0.019 0.014 0.034 1.074 1 0.485 -.122 0.017 0.25 1 1 -1 1 -1 1 0 1 0;0.344 -.056 0.84 -.085 -.051 -.388 0.868 0.04 0.015 0.034 1.035 1 0.489 -.104 0.016 0.25 1 1 1 0 1 0 0 0 0;0.336 -.06 0.807 -.085 -.045 -.402 0.867 0.034 0.015 0.034 0.996 1 0.488 -.107 0.016 0.25 1 1 1 0 1 0 0 0 0;0.327 -.074 0.773 -.086 -.047 -.416 0.867 0.012 0.015 0.034 0.955 1 0.485 -.123 0.016 0.25 1 1 0 1 0 -1 1 1 1;0.317 -.086 0.721 -.11 -.042 -.635 0.884 -.012 0.169 0.054 0.913 1 0.481 -.138 0.013 0.25 1 1 0 1 0 -1 1 1 1;0.305 -.094 0.667 -.135 -.044 -.661 0.901 -.025 0.177 0.075 0.869 1 0.477 -.149 0.01 0.25 0 1 0 1 0 -1 1 1 1;0.299 -.082 0.609 -.169 -.065 -.69 0.92 -.034 0.181 0.098 0.824 0.999 0.474 -.159 0.007 0.25 0 1 0 1 0 -1 1 1 1;0.297 -.069 0.547 -.213 -.09 -.689 0.942 -.039 0.153 0.122 0.778 0.997 0.471 -.167 0.004 0.25 0 1 -1 1 -1 1 0 1 0;0.297 -.073 0.478 -.265 -.095 -.678 0.964 -.041 0.105 0.144 0.73 0.994 0.47 -.171 0.002 0.25 0 1 -1 1 -1 -1 0 1 0;0.296 -.061 0.41 -.319 -.125 -.657 0.981 -.031 0.043 0.164 0.68 0.985 0.469 -.171 0 0.25 0 1 -1 1 -1 -1 0 1 0;0.275 -.011 0.349 -.505 0.188 -.691 1.106 -.31 0.052 0.183 0.63 0.96 0.469 -.17 0 0 0 1 0 -1 0 -1 1 1 1;0.206 0.073 0.302 -.444 0.022 -.756 1.097 -.274 0.204 0.2 0.578 0.892 0.47 -.163 0 0 0 0 0 1 0 0 1 0 1;0.157 0.128 0.224 -.409 -.151 -.761 1.086 -.218 0.303 0.216 0.524 0.771 0.466 -.143 0 0 0 0 0 1 0 -1 1 0 1;0.111 0.164 0.182 0.071 0.186 0.073 1.041 -.168 0.399 0.225 0.505 0.645 0.452 -.109 0 0 0 -1 -1 0 -1 0 0 0 0;0.078 0.211 0.175 0.053 0.198 0.053 0.954 -.071 0.595 0.23 0.528 0.491 0.411 -.061 0 0 0 0 0 0 0 0 1 0 0;0.052 0.259 0.149 0.034 0.234 0.034 0.849 0.026 0.739 0.232 0.55 0.294 0.357 -.001 0 0 0 0 -1 0 -1 0 0 0 0;0.03 0.302 0.105 0.031 0.231 -.005 0.718 0.174 0.85 0.231 0.57 0.073 0.294 0.07 0 0 0 0 -1 0 -1 -1 0 0 0;0.018 0.336 0.044 0.036 0.213 -.044 0.578 0.351 0.9 0.23 0.589 -.163 0.228 0.152 0 0 0 -1 1 0 1 0 0 0 1;0.021 0.354 -.022 0.051 0.189 -.072 0.435 0.517 0.9 0.229 0.607 -.381 0.161 0.23 0 0 0 -1 1 0 1 0 0 0 1;0.038 0.358 -.09 0.07 0.16 -.089 0.296 0.675 0.85 0.228 0.623 -.573 0.097 0.302 0 0 0 -1 1 0 1 0 0 0 1;0.068 0.348 -.153 0.09 0.131 -.094 0.171 0.82 0.751 0.227 0.637 -.731 0.039 0.368 0 0 0 -1 0 0 0 0 0 0 1;0.107 0.324 -.208 0.107 0.104 -.089 0.062 0.944 0.609 0.226 0.65 -.844 -.01 0.423 0 0 0 -1 1 0 1 0 0 0 1;0.156 0.289 -.249 0.12 0.08 -.075 -.018 1.039 0.431 0.225 0.662 -.907 -.045 0.464 0 0 0 -1 1 0 1 0 0 0 1;0.212 0.245 -.273 0.129 0.061 -.054 -.063 1.099 0.229 0.224 0.672 -.915 -.063 0.489 0 0 0 0 1 0 1 0 0 0 0;0.27 0.197 -.277 0.129 0.049 -.03 -.071 1.122 0.014 0.223 0.681 -.867 -.066 0.495 0 0 0 1 1 0 1 0 0 0 1;0.327 0.148 -.261 0.123 0.044 -.006 -.044 1.106 -.199 0.222 0.688 -.767 -.051 0.483 0 0 0 1 1 0 1 0 0 0 1;0.378 0.103 -.226 0.112 0.044 0.015 0.016 1.052 -.398 0.221 0.694 -.62 -.021 0.453 0 0 0 1 1 0 1 0 0 0 1;0.42 0.067 -.174 0.096 0.05 0.031 0.107 0.963 -.572 0.22 0.699 -.435 0.023 0.407 0 0 0 1 1 0 1 0 0 0 1;0.451 0.041 -.109 0.079 0.06 0.041 0.221 0.844 -.71 0.219 0.702 -.224 0.078 0.346 0 0 0 -1 1 0 1 0 0 0 0;0.469 0.028 -.037 0.06 0.073 0.042 0.352 0.701 -.806 0.218 0.703 0.003 0.141 0.274 0 0 0 0 1 0 1 -1 0 0 0;0.475 0.028 0.02 0.052 0.079 0.038 0.454 0.567 -.859 0.216 0.703 0.182 0.192 0.205 0 0 0 1 1 0 1 0 0 0 0;0.475 0.031 0.066 0.048 0.082 0.033 0.541 0.447 -.879 0.213 0.702 0.325 0.236 0.144 0 0 0 0 0 -1 0 -1 1 0 1;0.472 0.04 0.106 0.046 0.085 0.027 0.62 0.317 -.885 0.209 0.699 0.457 0.274 0.077 0 0 0 0 0 -1 0 1 0 0 0;0.467 0.049 0.142 0.044 0.086 0.024 0.688 0.225 -.863 0.203 0.695 0.556 0.307 0.029 0 0 0 1 1 0 1 0 0 0 0;0.46 0.055 0.174 0.043 0.086 0.022 0.749 0.146 -.83 0.196 0.689 0.635 0.334 -.013 0 0 0 0 0 0 0 0 1 0 0;0.453 0.061 0.203 0.043 0.086 0.021 0.799 0.079 -.792 0.187 0.682 0.699 0.356 -.05 0 0 0 0 1 -1 1 1 0 0 0;0.445 0.056 0.231 0.044 0.085 0.023 0.841 0.039 -.751 0.177 0.673 0.742 0.372 -.075 0 0 0 0 0 1 0 1 1 0 1;0.437 0.042 0.258 0.044 0.082 0.028 0.877 0.027 -.711 0.166 0.663 0.766 0.383 -.09 0 0 0 0 0 -1 0 -1 0 0 0;0.429 0.035 0.282 0.044 0.081 0.03 0.906 -.002 -.675 0.153 0.652 0.793 0.391 -.113 0 0 0 0 0 1 0 1 1 0 1;0.421 0.022 0.304 0.043 0.079 0.035 0.93 -.013 -.645 0.139 0.639 0.804 0.394 -.13 0 0 0 1 0 -.346 0.654 0.52 0 0 0;0.411 0 0.325 0.042 0.076 0.041 0.952 -.016 -.615 0.123 0.624 0.803 0.394 -.146 0 0 0 1 0 -.213 0.598 0.11 0 0 0;0.4 -.026 0.345 0.04 0.072 0.047 0.974 -.023 -.583 0.106 0.609 0.795 0.389 -.166 0 0 0 1 0 -.126 0.535 0.031 0 0 0;0.383 -.048 0.368 0.036 0.071 0.041 1.001 -.047 -.534 0.088 0.591 0.795 0.38 -.195 0 0 0 1 0 -.039 0.441 0 0 0 0;0.347 -.043 0.405 0.025 0.093 -.005 1.048 -.129 -.409 0.072 0.573 0.837 0.369 -.25 0 0 0 1 0 -.039 0.441 0 0 0 0;0.297 0.004 0.445 0.027 0.085 -.045 1.08 -.216 -.243 0.058 0.553 0.91 0.34 -.329 0 0 0 1 0 -.039 0.441 0 0 0 0;0.272 0.086 0.448 0.032 0.049 -.094 1.086 -.255 -.112 0.046 0.531 0.97 0.273 -.409 0 0 0 1 0 0.016 0.346 0 0 0 0;0.278 0.148 0.417 0.032 -.035 -.162 1.081 -.233 -.04 0.037 0.509 0.996 0.142 -.478 0 0.25 1 1 0 0.016 0.346 0 0 0 0
1.786 -4.971 0.26 0.389 -1.546 -.051 0.282 0.085 -.272 0.226 1.492 0.884 -.004 -.5 0 0 0 1 0 -1 0 1 0 1 0;1.653 -5.155 0.276 0.344 -1.555 -.053 0.296 0.081 -.264 0.21 1.49 0.909 -.021 -.5 0 0 0 1 0 1 0 -1 0 1 0;1.52 -5.328 0.347 0.302 -1.562 -.038 0.308 0.074 -.258 0.194 1.487 0.93 -.037 -.499 0 0 0 1 0 -1 0 1 0 1 0;1.384 -5.501 0.357 0.261 -1.567 -.042 0.322 0.069 -.249 0.176 1.482 0.948 -.052 -.497 0 0 0 1 0 0 0 -1 0 1 0;1.248 -5.663 0.433 0.223 -1.572 -.027 0.336 0.062 -.241 0.156 1.476 0.964 -.065 -.495 0 0 0 1 0 0 0 1 0 1 0;1.111 -5.826 0.431 0.187 -1.575 -.033 0.348 0.057 -.233 0.135 1.468 0.976 -.078 -.493 0 0 0 1 0 0 0 -1 0 1 0;0.979 -5.978 0.49 0.153 -1.577 -.021 0.359 0.05 -.227 0.113 1.459 0.984 -.09 -.491 0 0 0 1 0 0 0 1 0 1 0;0.849 -6.132 0.471 0.12 -1.578 -.03 0.37 0.046 -.221 0.089 1.448 0.989 -.101 -.489 0 0 0 1 0 0 0 -1 0 1 0;0.72 -6.275 0.538 0.089 -1.576 -.021 0.38 0.037 -.213 0.064 1.436 0.994 -.111 -.486 0 0 0 1 0 0 0 1 0 1 0;0.569 -6.384 0.873 0.044 -1.551 -.022 0.401 0.002 -.145 0.042 1.423 0.999 -.121 -.485 0 0.25 1 1 0 0 0 -1 0 1 0;0.475 -6.477 1.143 0.013 -1.543 -.093 0.417 -.012 -.041 0.031 1.408 1 -.128 -.483 0 0.25 1 1 0 0 0 -1 0 1 0;0.438 -6.603 1.161 -.011 -1.551 -.175 0.428 -.008 0.015 0.031 1.391 1 -.133 -.482 0 0.25 1 1 0 0 0 -1 0 1 0;0.417 -6.735 1.138 -.031 -1.555 -.192 0.44 -.004 0.017 0.032 1.374 1 -.138 -.481 0 0.25 1 1 0 0 0 -1 0 1 0;0.402 -6.867 1.116 -.05 -1.557 -.204 0.451 -.003 0.014 0.033 1.355 1 -.141 -.48 0 0.25 1 1 0 0 0 -1 0 1 0;0.39 -6.997 1.095 -.066 -1.557 -.216 0.462 -.001 0.012 0.033 1.334 1 -.145 -.479 0 0.25 1 1 0 0 0 -1 0 1 0;0.38 -7.127 1.075 -.082 -1.557 -.229 0.473 -.001 0.01 0.034 1.312 1 -.148 -.478 0 0.25 1 1 0 0 0 -1 0 1 0;0.37 -7.257 1.054 -.097 -1.556 -.242 0.483 -.001 0.009 0.034 1.289 1 -.151 -.477 0 0.25 1 1 0 0 0 -1 0 1 0;0.36 -7.387 1.032 -.11 -1.554 -.256 0.493 0 0.009 0.034 1.264 1 -.154 -.476 0 0.25 1 1 0 0 0 -1 0 1 0;0.349 -7.517 1.009 -.124 -1.553 -.27 0.503 0 0.009 0.034 1.237 1 -.157 -.475 0 0.25 1 1 0 0 0 -1 0 1 0;0.338 -7.646 0.986 -.137 -1.552 -.285 0.512 0 0.009 0.034 1.21 1 -.16 -.474 0 0.25 1 1 0 0 0 -1 0 1 0;0.325 -7.775 0.961 -.149 -1.55 -.299 0.521 0 0.009 0.034 1.181 1 -.163 -.473 0 0.25 1 1 0 0 0 -1 0 1 0;0.305 -7.749 0.934 -.28 0.917 -.33 0.53 0 0.009 0.034 1.149 1 -.166 -.472 0 0.25 1 1 0 0 0 -1 0 1 0;0.281 -7.673 0.906 -.292 0.916 -.344 0.538 0 0.009 0.034 1.116 1 -.169 -.47 0 0.25 1 1 0 0 0 -1 0 1 0;0.256 -7.596 0.877 -.303 0.915 -.358 0.546 0 0.009 0.034 1.081 1 -.173 -.469 0 0.25 1 1 0 0 0 -1 0 1 0;0.174 -7.522 0.846 -.304 0.9 -.372 0.552 0.008 0.009 0.034 1.045 1 -.179 -.467 0 0.25 1 1 1 0 1 -1 0 1 0;-.127 -7.449 0.811 -.278 0.883 -.386 0.558 0.008 0.009 0.034 1.007 1 -.199 -.459 0 0.25 1 1 1 0 1 -1 0 1 0;-.555 -7.359 0.772 -.237 0.866 -.4 0.563 0 0.009 0.034 0.968 1 -.227 -.445 0 0.25 1 1 1 0 1 -1 0 1 0;-.989 -7.244 0.73 -.197 0.858 -.413 0.569 -.017 0.009 0.034 0.928 1 -.255 -.43 0 0.25 1 1 0 0 0 -1 0 1 0;-1.239 -7.138 0.688 -.179 0.846 -.426 0.575 -.023 0.01 0.034 0.886 1 -.272 -.42 0 0.25 1 1 0 0 0 -1 0 1 0;-1.384 -7.044 0.649 -.173 0.83 -.44 0.582 -.019 0.01 0.034 0.843 1 -.282 -.413 0 0.25 1 1 0 0 0 -1 0 1 0;-1.472 -6.961 0.611 -.174 0.816 -.454 0.588 -.014 0.01 0.034 0.798 1 -.289 -.408 0 0.25 1 1 0 0 0 -1 0 1 0;-1.529 -6.885 0.572 -.178 0.805 -.468 0.595 -.01 0.01 0.034 0.752 1 -.294 -.405 0 0.25 1 1 0 0 0 -1 0 1 0;-1.569 -6.812 0.532 -.183 0.798 -.482 0.601 -.006 0.01 0.034 0.705 1 -.298 -.402 0 0.25 1 1 0 0 0 -1 0 1 0;-1.599 -6.743 0.491 -.19 0.793 -.496 0.607 -.004 0.01 0.034 0.656 1 -.301 -.399 0 0.25 1 1 0 -1 0 0 0 1 0;-1.624 -6.675 0.449 -.197 0.789 -.51 0.613 -.002 0.01 0.034 0.606 1 -.304 -.397 0 0.25 1 1 0 -1 0 0 0 1 0;-1.645 -6.608 0.406 -.205 0.787 -.524 0.618 -.002 0.01 0.034 0.554 1 -.307 -.395 0 0.25 1 1 0 -1 0 0 0 1 0;-1.666 -6.542 0.361 -.212 0.785 -.539 0.624 -.001 0.01 0.034 0.501 1 -.309 -.393 0 0.25 1 1 0 -1 0 0 0 1 0;-1.686 -6.476 0.316 -.219 0.783 -.553 0.629 -.001 0.011 0.034 0.447 1 -.312 -.391 0 0.25 1 1 0 -1 0 0 0 1 0;-1.705 -6.41 0.269 -.226 0.782 -.567 0.634 0 0.011 0.034 0.391 1 -.314 -.389 0 0.25 1 1 0 -1 0 0 0 1 0;-1.725 -6.345 0.221 -.233 0.781 -.581 0.639 0 0.011 0.034 0.334 1 -.317 -.387 0 0.25 1 1 0 -1 0 0 0 1 0;-1.745 -6.28 0.172 -.239 0.78 -.595 0.643 0 0.011 0.034 0.275 1 -.319 -.385 0 0.25 1 1 0 -1 0 0 0 1 0;-1.766 -6.215 0.122 -.246 0.779 -.608 0.648 0 0.011 0.034 0.216 1 -.321 -.383 0 0.25 1 1 0 -1 0 0 0 1 0;-1.795 -6.157 0.111 -.444 0.622 0.356 0.652 0 0.011 0.034 0.203 1 -.324 -.381 0 0.25 1 1 0 -1 0 -1 0 1 0;-1.832 -6.105 0.14 -.45 0.621 0.341 0.657 0 0.011 0.034 0.239 1 -.326 -.379 0 0.25 1 1 0 -1 0 -1 0 1 0;-1.87 -6.053 0.167 -.455 0.621 0.326 0.661 0 0.011 0.034 0.273 1 -.328 -.377 0 0.25 1 1 0 -1 0 -1 0 1 0;-1.908 -6.001 0.194 -.461 0.62 0.311 0.665 0 0.011 0.034 0.305 1 -.331 -.375 0 0.25 1 1 0 1 0 1 0 1 0;-1.947 -5.95 0.219 -.466 0.619 0.296 0.668 0 0.011 0.034 0.336 1 -.333 -.373 0 0.25 1 1 0 1 0 1 0 1 0;-1.986 -5.898 0.243 -.471 0.619 0.281 0.672 0 0.011 0.034 0.365 1 -.335 -.371 0 0.25 1 1 0 1 0 1 0 1 0;-2.026 -5.847 0.265 -.476 0.618 0.266 0.676 0 0.011 0.034 0.393 1 -.337 -.369 0 0.25 1 1 0 1 0 1 0 1 0;-2.065 -5.795 0.287 -.481 0.617 0.252 0.679 0 0.011 0.034 0.42 1 -.339 -.367 0 0.25 1 1 0 1 0 1 0 1 0;-2.106 -5.744 0.307 -.486 0.617 0.237 0.683 0 0.011 0.034 0.445 1 -.342 -.365 0 0.25 1 1 0 -1 0 -1 0 1 0;-2.147 -5.692 0.326 -.49 0.616 0.222 0.686 0 0.011 0.034 0.468 1 -.344 -.363 0 0.25 1 1 0 -1 0 -1 0 1 0;-2.188 -5.641 0.344 -.494 0.615 0.207 0.689 0 0.012 0.034 0.491 1 -.346 -.361 0 0.25 1 1 0 -1 0 -1 0 1 0;-2.189 -5.605 0.36 -.501 0.626 0.193 0.691 -.006 0.012 0.034 0.511 1 -.345 -.362 0 0.25 1 1 -1 1 -1 1 0 1 0;-2.039 -5.625 0.378 -.525 0.635 0.178 0.692 -.003 0.012 0.034 0.53 1 -.335 -.371 0 0.25 1 1 -1 1 -1 1 0 1 0;-1.796 -5.669 0.396 -.559 0.64 0.162 0.693 0.008 0.012 0.034 0.548 1 -.318 -.386 0 0.25 1 1 -1 1 -1 1 0 1 0;-1.543 -5.703 0.415 -.596 0.635 0.147 0.694 0.025 0.012 0.034 0.564 1 -.299 -.4 0 0.25 1 1 0 1 0 0 0 1 0;-1.419 -5.695 0.431 -.619 0.639 0.132 0.696 0.029 0.012 0.034 0.579 1 -.289 -.408 0 0.25 1 1 0 1 0 0 0 1 0;-1.372 -5.665 0.443 -.634 0.651 0.117 0.699 0.023 0.012 0.034 0.592 1 -.285 -.411 0 0.25 1 1 0 1 0 0 0 1 0;-1.367 -5.624 0.453 -.645 0.662 0.102 0.701 0.017 0.012 0.034 0.604 1 -.283 -.412 0 0.25 1 1 -1 0 -1 0 0 1 1;-1.267 -5.604 0.462 -.662 0.683 0.088 0.7 0.006 0.012 0.034 0.615 1 -.274 -.418 0 0.25 1 1 -1 0 -1 0 0 1 1;-1.047 -5.603 0.472 -.696 0.685 0.073 0.699 0.014 0.012 0.034 0.624 1 -.256 -.429 0 0.25 1 1 -1 0 -1 0 0 1 1;-.746 -5.603 0.484 -.739 0.675 0.057 0.698 0.031 0.012 0.034 0.631 1 -.231 -.443 0 0.25 1 1 -1 0 -1 0 0 0 0;-.387 -5.589 0.495 -.789 0.665 0.042 0.694 0.048 0.012 0.034 0.637 1 -.2 -.458 0.25 0.25 1 1 -1 0 -1 0 0 0 0;0.006 -5.549 0.505 -.843 0.655 0.027 0.689 0.061 0.012 0.034 0.642 1 -.165 -.472 0.25 0.25 1 1 -1 0 -1 0 0 0 0;0.415 -5.474 0.515 -.899 0.646 0.011 0.683 0.07 0.011 0.034 0.645 1 -.126 -.484 0.25 0.25 1 1 -1 0 -1 0 0 0 1;0.834 -5.363 0.524 -.956 0.625 -.004 0.676 0.084 0.011 0.034 0.647 1 -.085 -.493 0.25 0.25 1 1 -1 0 -1 0 0 0 1;1.264 -5.209 0.531 -1.014 0.585 -.02 0.666 0.106 0.011 0.034 0.647 1 -.041 -.498 0.25 0.25 1 1 -1 0 -1 0 0 0 1;1.697 -5.01 0.538 -1.075 0.527 -.035 0.657 0.138 0.011 0.034 0.646 1 0.007 -.5 0.249 0.25 1 1 -1 -1 -1 -1 0 1 0;2.122 -4.765 0.543 -1.148 0.465 -.051 0.657 0.164 0.011 0.034 0.643 1 0.056 -.497 0.247 0.25 1 1 -1 -1 -1 -1 0 1 0;2.53 -4.471 0.546 -1.216 0.407 -.066 0.653 0.182 0.011 0.034 0.639 1 0.106 -.489 0.244 0.25 1 1 -1 -1 -1 -1 0 1 0;2.912 -4.13 0.548 -1.278 0.351 -.082 0.647 0.191 0.011 0.034 0.634 1 0.157 -.475 0.241 0.25 1 1 -1 0 -1 -1 0 1 0;3.257 -3.746 0.548 -1.335 0.296 -.097 0.64 0.193 0.011 0.034 0.627 1 0.208 -.455 0.238 0.25 1 1 -1 0 -1 -1 0 1 0;3.555 -3.324 0.546 -1.386 0.243 -.112 0.633 0.188 0.011 0.034 0.618 1 0.256 -.429 0.235 0.25 1 1 -1 0 -1 -1 0 1 0;3.798 -2.876 0.542 -1.431 0.191 -.128 0.628 0.177 0.011 0.034 0.608 1 0.301 -.399 0.233 0.25 1 1 -1 0 -1 -1 0 1 0;3.982 -2.411 0.536 -1.471 0.139 -.143 0.624 0.162 0.01 0.034 0.597 1 0.343 -.364 0.23 0.25 1 1 -1 0 -1 -1 0 1 0;4.103 -1.943 0.527 -1.505 0.088 -.157 0.623 0.144 0.01 0.034 0.585 1 0.38 -.325 0.227 0.25 1 1 -1 0 -1 -1 0 1 0;4.153 -1.51 0.526 -1.536 0.033 -.177 0.629 0.131 0.013 0.034 0.57 1 0.41 -.287 0.224 0.25 1 1 0 -1 0 0 0 1 0;4.118 -1.207 0.54 -1.565 0.011 -.2 0.642 0.109 0.016 0.035 0.555 1 0.428 -.259 0.222 0.25 1 1 0 -1 0 0 0 1 0;4.037 -1.01 0.535 -1.592 0.013 -.216 0.659 0.081 0.016 0.035 0.538 1 0.438 -.24 0.219 0.25 1 1 0 -1 0 0 0 1 0;3.933 -.888 0.508 -1.619 0.024 -.226 0.677 0.057 0.014 0.035 0.519 1 0.445 -.228 0.216 0.25 1 1 0 -1 0 0 0 1 0;3.815 -.814 0.467 -1.646 0.036 -.232 0.696 0.039 0.01 0.034 0.5 1 0.448 -.222 0.213 0.25 1 1 0 -1 0 0 0 1 0;3.687 -.767 0.429 -1.671 0.045 -.242 0.714 0.026 0.01 0.034 0.478 1 0.45 -.218 0.21 0.25 1 1 0 -1 0 0 0 1 0;3.558 -.712 0.405 -1.691 0.056 -.258 0.728 0.011 0.011 0.034 0.456 1 0.452 -.213 0.208 0.25 1 1 -1 0 -1 -1 0 1 0;3.44 -.579 0.385 -1.711 0.031 -.274 0.743 0.009 0.012 0.034 0.432 1 0.459 -.198 0.205 0.25 1 1 -1 0 -1 -1 0 1 0;3.321 -.407 0.363 -1.73 -.016 -.289 0.757 0.017 0.013 0.034 0.406 1 0.468 -.176 0.202 0.25 1 1 -1 0 -1 -1 0 1 0;3.192 -.243 0.34 -1.748 -.073 -.304 0.772 0.032 0.013 0.034 0.379 1 0.476 -.154 0.199 0.25 1 1 0 -1 0 -1 0 1 0;3.051 -.157 0.315 -1.766 -.097 -.318 0.787 0.033 0.013 0.034 0.351 1 0.48 -.141 0.197 0.25 1 1 0 -1 0 -1 0 1 0;2.905 -.113 0.288 -1.786 -.1 -.333 0.803 0.027 0.013 0.034 0.321 1 0.482 -.134 0.194 0.25 1 1 0 -1 0 -1 0 1 0;2.756 -.092 0.255 -1.806 -.098 -.544 0.82 0.019 0.162 0.039 0.29 1 0.483 -.131 0.191 0.25 1 1 0 0 0 0 1 1 0;2.605 -.082 0.209 -1.827 -.096 -.569 0.836 0.015 0.17 0.059 0.257 1 0.483 -.129 0.188 0.25 1 1 0 0 0 0 1 1 0;2.453 -.077 0.16 -1.848 -.104 -.598 0.854 0.017 0.18 0.081 0.223 1 0.483 -.128 0.185 0.25 0 1 0 0 0 0 1 1 0;2.298 -.074 0.103 -1.872 -.113 -.625 0.872 0.022 0.192 0.104 0.188 1 0.484 -.127 0.183 0.25 0 1 0 1 0 0 1 1 1;2.148 -.072 0.055 -1.796 -.108 -.044 0.893 0.026 0.191 0.129 0.198 1 0.484 -.126 0.18 0.25 0 1 0 0 0 0 0 1 0;1.998 -.073 0.012 -1.819 -.116 -.009 0.913 0.03 0.163 0.154 0.218 1 0.484 -.125 0.177 0.25 0 1 0 0 0 0 0 1 1;1.846 -.075 -.022 -1.842 -.124 0.023 0.933 0.034 0.136 0.177 0.237 0.999 0.484 -.125 0.174 0.25 0 1 0 0 0 0 0 1 1;1.691 -.071 -.048 -1.863 -.139 0.051 0.952 0.039 0.11 0.199 0.254 0.998 0.484 -.122 0.172 0.25 0 1 -1 0 -1 1 0 1 0;1.535 -.056 -.066 -1.883 -.171 0.067 0.97 0.05 0.09 0.22 0.27 0.996 0.485 -.115 0.169 0.25 0 1 0 -1 0 0 0 1 0;1.378 -.044 -.061 -1.902 -.207 0.057 0.985 0.065 0.082 0.239 0.284 0.993 0.487 -.106 0.166 0.25 0 1 -1 -1 -1 0 0 1 0;1.22 -.029 -.04 -1.92 -.255 0.021 0.999 0.088 0.089 0.258 0.297 0.99 0.489 -.095 0.163 0.25 0 1 0 -1 0 0 0 1 0;1.053 -.008 0.025 -2.099 0.098 -.032 1.131 -.185 0.093 0.274 0.308 0.993 0.493 -.084 0.16 0 0 1 0 -1 0 -1 1 1 1;0.864 0.029 0.154 -2.072 0.029 -.36 1.108 -.134 0.279 0.288 0.318 0.987 0.489 -.071 0.158 0 0 1 1 1 1 1 0 1 0;0.673 0.063 0.193 -2.019 -.066 -.586 1.072 -.066 0.41 0.301 0.326 0.935 0.476 -.049 0.156 0 0 0 0 -1 0 0 0 0 0;0.479 0.092 0.203 -1.911 -.208 -.854 1.003 0.026 0.56 0.312 0.333 0.823 0.449 -.013 0.156 0 0 0 -1 -1 -1 0 0 0 0;0.295 0.104 0.165 -1.752 -.402 -1.091 0.907 0.144 0.689 0.322 0.339 0.661 0.408 0.037 0.156 0 0 0 -1 -1 -1 0 0 0 0;0.205 0.104 0.196 0.218 0.418 0.64 0.642 0.082 0.695 0.323 0.36 0.504 0.334 0.042 0.156 0 0 -1 -1 0 -1 0 0 0 1;0.168 0.161 0.277 0.097 0.465 0.626 0.481 0.144 0.805 0.322 0.401 0.304 0.249 0.076 0.156 0 0 -1 0 0 0 0 0 0 0;0.118 0.251 0.32 0 0.55 0.549 0.329 0.276 0.845 0.321 0.441 0.065 0.168 0.146 0.156 0 0 -1 0 0 0 0 0 0 1;0.06 0.358 0.323 -.072 0.628 0.437 0.186 0.424 0.827 0.32 0.479 -.178 0.093 0.224 0.156 0 0 0 -1 0 -1 -1 0 0 0;0.001 0.472 0.277 -.124 0.689 0.295 0.057 0.579 0.749 0.319 0.515 -.415 0.025 0.306 0.156 0 0 1 0 1 1 1 0 0 0;-.03 0.577 0.193 -.135 0.723 0.153 -.002 0.712 0.626 0.318 0.551 -.579 -.007 0.376 0.156 0 0 1 0 1 1 1 0 0 0;-.042 0.666 0.067 -.138 0.731 0.005 -.007 0.828 0.461 0.316 0.584 -.698 -.016 0.437 0.154 0 0 1 0 1 1 1 0 1 0;-.043 0.725 -.088 -.13 0.709 -.138 -.01 0.908 0.271 0.314 0.616 -.804 -.024 0.478 0.151 0 0 1 0 0 1 1 0 1 0;-.018 0.752 -.244 -.102 0.668 -.257 -.013 0.943 0.092 0.312 0.647 -.903 -.033 0.496 0.149 0 0 1 0 0 1 1 0 1 0;0.038 0.753 -.393 -.057 0.617 -.354 0.012 0.944 -.072 0.311 0.676 -.961 -.029 0.498 0.146 0 0 1 0 -1 1 1 0 1 0;0.125 0.728 -.53 0 0.556 -.431 0.064 0.92 -.219 0.309 0.704 -.967 -.011 0.486 0.143 0 0 1 0 -1 1 1 0 1 0;0.24 0.677 -.647 0.064 0.487 -.49 0.142 0.873 -.345 0.308 0.731 -.921 0.021 0.462 0.14 0 0 1 0 -1 1 1 0 1 0;0.379 0.602 -.735 0.135 0.41 -.53 0.24 0.809 -.442 0.307 0.755 -.824 0.065 0.426 0.137 0 0 1 0 -1 1 1 0 1 0;0.535 0.508 -.786 0.208 0.328 -.549 0.35 0.733 -.508 0.306 0.779 -.681 0.118 0.382 0.135 0 0 1 0 -1 1 1 1 1 0;0.701 0.4 -.794 0.281 0.243 -.546 0.467 0.648 -.542 0.306 0.801 -.499 0.177 0.329 0.132 0 0 1 0 -1 -1 0 1 1 0;0.834 0.315 -.781 0.33 0.172 -.529 0.553 0.585 -.549 0.305 0.821 -.332 0.222 0.285 0.129 0 0 1 0 -1 -1 0 1 1 0;0.947 0.259 -.751 0.362 0.122 -.504 0.62 0.545 -.536 0.305 0.84 -.189 0.257 0.252 0.126 0 0 1 0 -1 -1 0 1 1 0;1.048 0.226 -.71 0.386 0.087 -.473 0.675 0.523 -.514 0.304 0.858 -.059 0.286 0.227 0.124 0 0 1 0 -1 -1 0 1 1 0;1.138 0.217 -.661 0.402 0.065 -.441 0.716 0.517 -.487 0.303 0.874 0.056 0.31 0.211 0.121 0 0 1 0 -1 -1 0 1 1 0;1.217 0.233 -.61 0.411 0.055 -.409 0.745 0.527 -.458 0.302 0.888 0.158 0.328 0.203 0.118 0 0 1 0 -1 0 0 1 1 0;1.285 0.262 -.558 0.414 0.052 -.379 0.766 0.546 -.43 0.301 0.902 0.247 0.342 0.2 0.115 0 0 1 0 -1 0 0 1 1 0;1.345 0.297 -.509 0.413 0.051 -.351 0.783 0.567 -.404 0.3 0.913 0.325 0.354 0.2 0.112 0 0 1 0 -1 0 0 1 1 0;1.399 0.333 -.461 0.407 0.052 -.326 0.798 0.588 -.379 0.299 0.923 0.393 0.364 0.2 0.11 0 0 1 0 -1 1 0 1 1 0;1.449 0.36 -.417 0.399 0.052 -.304 0.814 0.604 -.357 0.298 0.932 0.451 0.374 0.199 0.107 0 0 1 0 -1 1 0 1 1 0;1.499 0.377 -.363 0.391 0.049 -.281 0.835 0.614 -.329 0.298 0.94 0.506 0.386 0.195 0.104 0 0 1 0 -1 1 0 1 1 0;1.552 0.383 -.282 0.385 0.044 -.253 0.865 0.618 -.287 0.297 0.945 0.565 0.402 0.19 0.101 0 0 1 0 -1 1 0 1 1 0;1.605 0.375 -.171 0.381 0.037 -.22 0.902 0.616 -.228 0.296 0.95 0.626 0.421 0.181 0.099 0 0 1 0 -1 1 0 1 1 0;1.652 0.353 -.029 0.377 0.027 -.182 0.942 0.605 -.152 0.295 0.953 0.686 0.442 0.169 0.096 0 0 1 0 -1 1 0 1 1 0;1.684 0.315 0.146 0.371 0.016 -.14 0.982 0.587 -.056 0.294 0.954 0.741 0.462 0.154 0.093 0 0 1 0 -1 1 1 1 1 0;1.692 0.251 0.36 0.373 0.011 -.092 1.005 0.553 0.077 0.292 0.954 0.768 0.478 0.136 0.09 0 0 1 0 -1 1 1 1 1 0;1.668 0.156 0.59 0.375 0.009 -.039 1.008 0.503 0.232 0.29 0.953 0.756 0.486 0.115 0.087 0 0 1 0 0 0 1 0 1 0;1.619 0.032 0.796 0.37 0.005 0.011 0.992 0.438 0.384 0.286 0.95 0.702 0.485 0.089 0.085 0 0 1 0 0 0 1 0 1 0;1.55 -.128 0.967 0.358 -.006 0.058 0.961 0.353 0.524 0.281 0.946 0.61 0.477 0.056 0.082 0 0 1 0 1 -1 -1 1 1 0;1.473 -.262 1.103 0.341 -.017 0.1 0.92 0.28 0.63 0.274 0.94 0.526 0.463 0.026 0.079 0 0 1 0 1 -1 -1 1 1 0;1.399 -.33 1.221 0.321 -.023 0.137 0.878 0.247 0.7 0.266 0.933 0.48 0.448 0.008 0.076 0 0 1 0 1 -1 -1 1 1 0;1.334 -.328 1.332 0.299 -.02 0.169 0.84 0.254 0.743 0.255 0.925 0.472 0.434 0.005 0.074 0 0 1 0 1 -1 0 1 1 0;1.282 -.294 1.426 0.277 -.011 0.196 0.808 0.28 0.769 0.243 0.915 0.477 0.422 0.009 0.071 0 0 1 0 1 -1 0 1 0 0;1.248 -.25 1.501 0.268 -.003 0.207 0.775 0.314 0.789 0.229 0.903 0.481 0.413 0.017 0.071 0 0 1 0 1 -1 0 1 0 0;1.233 -.195 1.556 0.261 0.006 0.215 0.749 0.353 0.798 0.214 0.89 0.487 0.407 0.028 0.071 0 0 1 0 1 -1 0 1 0 0;1.238 -.131 1.594 0.256 0.018 0.219 0.728 0.397 0.796 0.197 0.876 0.495 0.405 0.042 0.071 0 0 1 0 1 -1 0 1 0 0;1.264 -.056 1.613 0.254 0.032 0.219 0.713 0.446 0.784 0.179 0.86 0.505 0.407 0.059 0.071 0 0 1 0 1 -1 0 1 0 0;1.308 0.029 1.613 0.254 0.048 0.216 0.702 0.498 0.763 0.16 0.843 0.516 0.411 0.079 0.071 0 0 1 0 1 0 0 1 0 0;1.371 0.1 1.593 0.256 0.061 0.209 0.699 0.541 0.736 0.139 0.825 0.521 0.418 0.096 0.071 0 0 1 0 1 0 1 1 0 0;1.453 0.111 1.556 0.261 0.066 0.201 0.705 0.554 0.72 0.116 0.805 0.494 0.428 0.102 0.071 0 0 1 0 1 0 1 0 0 0;1.556 0.071 1.495 0.265 0.065 0.194 0.724 0.54 0.711 0.092 0.783 0.432 0.441 0.1 0.07 0 0 1 0 1 0 1 0 1 0
0.715 0.451 -.356 -.402 -.415 0.268 0.302 0.286 -.007 0.498 1.176 -.259 0.151 0.459 0.192 0.25 0 1 0 0 1 1 0 1 0;0.682 0.442 -.297 -.411 -.435 0.23 0.3 0.287 0.021 0.52 1.17 -.299 0.154 0.468 0.191 0.25 0 1 0 0 1 0 0 0 0;0.651 0.42 -.246 -.433 -.448 0.195 0.307 0.285 0.048 0.541 1.162 -.328 0.158 0.472 0.189 0.25 0 1 0 -1 -1 0 0 1 0;0.619 0.393 -.195 -.462 -.457 0.158 0.317 0.282 0.075 0.563 1.153 -.339 0.161 0.473 0.186 0.25 0 1 0 -1 1 0 0 0 0;0.588 0.358 -.146 -.494 -.46 0.118 0.325 0.277 0.103 0.586 1.142 -.334 0.165 0.472 0.183 0.25 0 1 0 -1 -1 0 0 0 0;0.552 0.324 -.098 -.506 -.463 0.075 0.317 0.273 0.133 0.608 1.13 -.313 0.165 0.47 0.183 0.25 0 1 0 -1 0 0 0 0 0;0.514 0.286 -.057 -.512 -.463 0.033 0.303 0.269 0.161 0.629 1.117 -.285 0.164 0.468 0.183 0.25 0 1 0 1 0 0 0 0 0;0.474 0.248 -.027 -.515 -.462 -.005 0.288 0.265 0.186 0.649 1.102 -.258 0.162 0.466 0.183 0.25 0 1 0 -1 0 0 0 0 0;0.432 0.208 -.002 -.517 -.459 -.041 0.271 0.261 0.209 0.668 1.085 -.226 0.159 0.463 0.183 0.25 0 1 0 1 0 0 0 0 0;0.389 0.169 0.012 -.517 -.457 -.067 0.254 0.261 0.224 0.685 1.068 -.191 0.155 0.462 0.183 0.25 0 1 0 -1 0 -1 0 0 0;0.346 0.129 0.018 -.518 -.456 -.077 0.236 0.269 0.229 0.701 1.048 -.138 0.153 0.465 0.183 0.25 0 1 0 0 1 -1 0 0 0;0.303 0.088 0.02 -.522 -.453 -.077 0.22 0.281 0.226 0.716 1.028 -.082 0.155 0.468 0.183 0.25 0 1 0 0 0 0 0 0 0;0.274 0.051 0.016 0.236 0.081 -.059 0.156 0.273 0.224 0.727 1.018 -.041 0.16 0.47 0.183 0.25 0 1 0 0 0 0 0 0 0;0.295 0.052 0.002 0.224 0.07 -.069 0.164 0.29 0.198 0.733 1.045 -.028 0.171 0.47 0.181 0.25 0 1 0 -1 1 0 0 1 0;0.315 0.047 -.008 0.202 0.057 -.075 0.182 0.303 0.175 0.74 1.069 -.001 0.186 0.463 0.178 0.25 0 1 0 -1 1 -1 0 1 0;0.332 0.036 -.015 0.181 0.041 -.078 0.201 0.316 0.145 0.748 1.092 0.051 0.206 0.449 0.176 0.25 0 1 0 -1 1 -1 0 1 0;0.348 0.02 -.016 0.16 0.022 -.077 0.221 0.326 0.108 0.757 1.114 0.129 0.23 0.424 0.173 0.25 0 1 0 -1 -1 -1 0 1 0;0.361 0.005 -.01 0.14 0.005 -.074 0.239 0.335 0.066 0.766 1.134 0.231 0.253 0.389 0.17 0.25 0 1 0 -1 -1 -1 0 1 0;0.372 -.007 0.004 0.119 -.011 -.066 0.255 0.34 0.02 0.776 1.153 0.351 0.276 0.344 0.167 0.25 0 1 0 -1 -1 -1 0 1 0;0.38 -.013 0.025 0.099 -.025 -.056 0.271 0.338 -.027 0.786 1.17 0.474 0.299 0.291 0.165 0.25 0 1 0 -1 -1 -1 0 1 0;0.384 -.012 0.049 0.078 -.034 -.045 0.286 0.331 -.072 0.797 1.185 0.584 0.32 0.236 0.162 0.25 0 1 0 1 -1 -1 0 1 0;0.387 -.003 0.067 0.056 -.042 -.035 0.299 0.317 -.122 0.808 1.2 0.663 0.336 0.178 0.159 0.25 0 1 0 1 -1 -1 0 1 0;0.387 0.01 0.078 0.034 -.047 -.025 0.311 0.296 -.172 0.819 1.212 0.708 0.347 0.119 0.156 0.25 0 1 0 0 0 0 0 1 0;0.386 0.022 0.086 0.011 -.05 -.017 0.324 0.271 -.212 0.83 1.224 0.728 0.358 0.068 0.153 0.25 0 1 0 0 0 0 0 1 0;0.383 0.034 0.093 -.012 -.052 -.01 0.338 0.244 -.242 0.842 1.234 0.732 0.368 0.026 0.151 0.25 0 1 0 0 -1 0 0 1 0;0.377 0.047 0.098 -.034 -.054 -.005 0.351 0.221 -.266 0.854 1.242 0.726 0.378 -.007 0.148 0.25 0 1 0 0 0 0 0 1 0;0.37 0.06 0.102 -.057 -.055 0 0.364 0.2 -.285 0.866 1.249 0.712 0.386 -.032 0.145 0.25 0 1 0 1 -1 0 0 1 0;0.361 0.073 0.101 -.08 -.057 0.003 0.372 0.186 -.303 0.877 1.255 0.691 0.391 -.047 0.142 0.25 0 1 0 1 0 1 0 1 0;0.352 0.079 0.098 -.102 -.06 0.005 0.377 0.185 -.316 0.889 1.259 0.679 0.391 -.047 0.14 0.25 0 1 0 1 0 1 0 1 0;0.342 0.081 0.093 -.124 -.063 0.007 0.378 0.197 -.327 0.901 1.261 0.678 0.388 -.034 0.137 0.25 0 1 0 1 0 1 0 1 0;0.331 0.08 0.09 -.146 -.067 0.007 0.377 0.215 -.333 0.913 1.262 0.683 0.382 -.016 0.134 0.25 0 1 0 -1 0 0 1 1 0;0.317 0.078 0.089 -.168 -.071 0.007 0.378 0.231 -.338 0.924 1.262 0.691 0.379 0.001 0.131 0.25 0 1 0 1 0 0 0 1 0;0.302 0.076 0.084 -.18 -.075 0.01 0.368 0.246 -.347 0.936 1.26 0.688 0.372 0.014 0.13 0.25 0 1 0 1 0 0 0 0 0;0.289 0.073 0.077 -.179 -.079 0.015 0.345 0.258 -.36 0.946 1.257 0.678 0.362 0.026 0.13 0.25 0 1 0 -1 0 0 0 0 0;0.275 0.069 0.073 -.179 -.083 0.018 0.325 0.268 -.371 0.954 1.252 0.67 0.353 0.036 0.13 0.25 0 1 0 1 0 0 1 0 0;0.285 0.083 0.067 0.109 -.051 0.046 0.279 0.253 -.406 0.958 1.268 0.631 0.344 0.029 0.13 0.25 0 1 0 -1 -1 -1 1 1 0;0.295 0.081 0.06 0.087 -.05 0.043 0.272 0.252 -.423 0.963 1.279 0.609 0.333 0.028 0.127 0.25 0 1 0 -1 -1 -1 1 1 0;0.301 0.084 0.055 0.065 -.048 0.044 0.269 0.241 -.442 0.968 1.289 0.583 0.326 0.019 0.124 0.25 0 1 0 -1 0 0 1 1 0;0.304 0.086 0.054 0.042 -.046 0.045 0.272 0.231 -.455 0.972 1.297 0.567 0.325 0.011 0.122 0.25 0 1 0 -1 0 0 1 1 0;0.305 0.087 0.057 0.019 -.045 0.046 0.279 0.221 -.465 0.977 1.304 0.558 0.327 0.005 0.119 0.25 0 1 0 0 0 0 1 1 0;0.304 0.089 0.058 -.004 -.045 0.047 0.285 0.212 -.475 0.982 1.309 0.547 0.328 -.002 0.116 0.25 0 1 0 1 0 0 1 1 0;0.303 0.09 0.056 -.027 -.045 0.049 0.285 0.204 -.488 0.987 1.313 0.53 0.325 -.007 0.113 0.25 0 1 0 0 0 0 1 1 0;0.299 0.09 0.054 -.049 -.045 0.05 0.286 0.196 -.501 0.992 1.315 0.514 0.322 -.013 0.11 0.25 0 1 0 1 0 0 1 1 0;0.294 0.09 0.051 -.071 -.046 0.053 0.282 0.189 -.515 0.997 1.316 0.494 0.316 -.018 0.108 0.25 0 1 0 1 0 1 1 1 0;0.288 0.089 0.046 -.093 -.048 0.056 0.271 0.195 -.527 1.002 1.316 0.48 0.304 -.013 0.105 0.25 0 1 0 0 0 0 1 0 0;0.281 0.086 0.042 -.091 -.05 0.059 0.242 0.207 -.536 1.006 1.314 0.471 0.292 -.004 0.105 0.25 0 1 0 1 0 0 1 1 0;0.279 0.082 0.035 0.052 -.057 0.037 0.215 0.215 -.548 1.009 1.314 0.452 0.275 0.001 0.102 0.25 0 1 0 -1 0 0 1 1 0;0.284 0.076 0.025 0.03 -.058 0.034 0.197 0.221 -.559 1.012 1.318 0.429 0.257 0.003 0.099 0.25 0 1 0 -1 0 0 1 1 0;0.286 0.07 0.018 0.008 -.059 0.033 0.186 0.226 -.566 1.016 1.32 0.412 0.245 0.004 0.097 0.25 0 1 0 -1 0 0 1 1 0;0.286 0.064 0.014 -.015 -.06 0.033 0.18 0.229 -.572 1.019 1.322 0.401 0.237 0.003 0.094 0.25 0 1 0 0 0 0 1 1 0;0.284 0.058 0.011 -.038 -.061 0.034 0.175 0.231 -.578 1.023 1.321 0.389 0.23 0 0.091 0.25 0 1 0 0 0 0 1 1 0;0.281 0.053 0.008 -.045 -.061 0.035 0.159 0.232 -.583 1.027 1.32 0.378 0.225 -.003 0.09 0.25 0 1 0 0 0 0 1 0 0;0.278 0.046 0.004 0.04 -.086 0.011 0.133 0.233 -.589 1.029 1.317 0.363 0.218 -.009 0.09 0.25 0 1 0 1 0 0 1 0 0;0.281 0.037 -.005 0.028 -.087 0.01 0.114 0.231 -.595 1.03 1.317 0.339 0.207 -.018 0.089 0.25 0 1 0 -1 -1 0 1 1 0;0.282 0.031 -.011 0.004 -.087 0.01 0.108 0.23 -.599 1.031 1.315 0.324 0.202 -.026 0.086 0.25 0 1 0 -1 0 0 1 1 0;0.281 0.024 -.014 -.019 -.087 0.01 0.109 0.229 -.603 1.032 1.311 0.317 0.203 -.035 0.083 0.25 0 1 0 0 0 0 1 1 0;0.278 0.018 -.016 -.042 -.088 0.011 0.11 0.227 -.606 1.034 1.306 0.31 0.205 -.046 0.081 0.25 0 1 0 1 0 0 1 1 0;0.278 0.01 -.022 0.036 -.115 -.022 0.1 0.224 -.611 1.036 1.304 0.295 0.203 -.06 0.078 0.25 0 1 0 -1 -1 0 1 1 0;0.279 0.003 -.028 0.013 -.115 -.021 0.098 0.222 -.614 1.039 1.301 0.285 0.206 -.073 0.075 0.25 0 1 0 0 -1 0 1 1 0;0.279 -.001 -.033 -.009 -.115 -.021 0.096 0.22 -.618 1.042 1.297 0.278 0.213 -.087 0.072 0.25 0 1 0 0 0 0 1 1 0;0.277 -.005 -.037 -.03 -.116 -.02 0.095 0.217 -.621 1.045 1.292 0.272 0.222 -.103 0.069 0.25 0 1 0 0 0 0 1 1 0;0.273 -.01 -.041 -.052 -.117 -.019 0.095 0.215 -.624 1.048 1.285 0.267 0.233 -.122 0.067 0.25 0 1 0 0 0 0 1 1 0;0.273 -.015 -.048 0.034 -.152 -.07 0.088 0.211 -.627 1.052 1.28 0.26 0.245 -.143 0.064 0.25 0 1 0 -1 -1 0 1 1 0;0.275 -.019 -.053 0.015 -.151 -.069 0.092 0.21 -.628 1.056 1.274 0.264 0.266 -.164 0.061 0.25 0 1 0 -1 -1 1 1 1 0;0.277 -.019 -.056 -.001 -.148 -.074 0.102 0.231 -.622 1.06 1.268 0.297 0.296 -.173 0.058 0.25 0 1 0 -1 -1 1 1 1 0;0.278 -.013 -.056 -.016 -.144 -.084 0.117 0.274 -.604 1.064 1.26 0.362 0.332 -.172 0.056 0.25 0 1 0 -1 -1 1 1 1 0;0.279 -.003 -.053 -.027 -.136 -.098 0.134 0.334 -.572 1.069 1.25 0.454 0.372 -.166 0.053 0.25 0 1 0 -1 -1 1 1 1 0;0.279 0.012 -.045 -.035 -.125 -.116 0.15 0.406 -.523 1.074 1.239 0.565 0.411 -.159 0.05 0.25 0 1 0 -1 -1 1 1 1 0;0.263 0.023 -.025 -.662 -.424 0.24 0.161 0.484 -.453 1.078 1.221 0.686 0.441 -.16 0.047 0.25 0 1 0 -1 -1 1 1 1 0;0.289 -.058 0 0.686 -1.226 0.253 -.247 0.486 -.364 1.06 1.193 0.74 0.433 -.196 0.044 0.25 0 1 0 -1 -1 -1 1 1 0;0.339 -.156 0.002 0.466 -1.241 0.163 -.25 0.503 -.329 1.039 1.16 0.763 0.421 -.23 0.042 0.25 0 1 0 -1 -1 -1 1 1 0;0.383 -.249 0.006 0.476 -1.231 0.13 -.254 0.5 -.323 1.018 1.12 0.768 0.411 -.26 0.039 0.25 0 1 0 -1 -1 -1 0 1 0;0.434 -.336 0.026 0.496 -1.21 0.157 -.258 0.479 -.343 0.996 1.079 0.762 0.405 -.282 0.036 0.25 0 1 0 -1 -1 -1 0 1 0;0.493 -.411 0.072 0.524 -1.175 0.235 -.259 0.441 -.382 0.974 1.037 0.743 0.403 -.294 0.033 0.25 0 1 0 -1 -1 -1 0 1 0;0.559 -.467 0.153 0.555 -1.118 0.354 -.256 0.385 -.435 0.951 0.993 0.706 0.404 -.292 0.031 0.25 0 1 0 -1 -1 -1 0 1 0;0.629 -.493 0.271 0.584 -1.03 0.504 -.245 0.307 -.493 0.928 0.947 0.646 0.405 -.272 0.028 0.25 0 1 0 1 -1 -1 0 1 0;0.704 -.475 0.411 0.614 -.903 0.659 -.231 0.209 -.544 0.904 0.901 0.551 0.404 -.233 0.025 0.25 0 1 0 1 -1 -1 0 1 0;0.784 -.403 0.558 0.645 -.732 0.802 -.216 0.092 -.578 0.879 0.853 0.42 0.403 -.172 0.022 0.25 0 1 0 1 -1 -1 1 1 0;0.866 -.279 0.692 0.673 -.533 0.91 -.197 -.031 -.588 0.853 0.803 0.27 0.401 -.098 0.019 0.25 0 1 0 1 -1 0 1 1 0;0.947 -.123 0.792 0.697 -.335 0.966 -.175 -.141 -.577 0.826 0.752 0.135 0.396 -.022 0.017 0.25 0 1 0 1 -1 0 1 1 0;1.025 0.058 0.86 0.722 -.146 0.98 -.151 -.234 -.553 0.797 0.7 0.022 0.389 0.053 0.015 0.25 0 1 0 -1 1 1 0 0 0;1.081 0.217 0.922 0.738 -.008 0.978 -.126 -.295 -.535 0.767 0.646 -.04 0.373 0.11 0.015 0.25 0 1 0 -1 -1 1 0 0 0;1.107 0.353 1.004 0.727 0.087 0.98 -.086 -.324 -.53 0.735 0.591 -.056 0.348 0.152 0.015 0.25 0 1 0 -1 -1 1 0 0 0;1.099 0.465 1.117 0.694 0.144 0.996 -.032 -.327 -.539 0.702 0.535 -.038 0.313 0.178 0.015 0.25 0 1 0 -1 -1 1 0 0 0;1.052 0.541 1.268 0.639 0.166 1.026 0.033 -.301 -.559 0.667 0.477 -.001 0.27 0.188 0.015 0.25 0 1 0 -1 -1 1 0 0 0;0.964 0.566 1.453 0.567 0.152 1.069 0.105 -.247 -.582 0.631 0.418 0.044 0.22 0.18 0.015 0.25 0 1 0 -1 -1 1 0 0 0;0.842 0.526 1.658 0.485 0.101 1.113 0.176 -.167 -.598 0.593 0.357 0.08 0.166 0.151 0.015 0.25 0 1 0 -1 -1 1 0 0 0;0.708 0.418 1.858 0.405 0.021 1.147 0.239 -.072 -.601 0.553 0.295 0.098 0.116 0.105 0.015 0.25 0 1 0 -1 1 1 0 0 0;0.566 0.227 2.043 0.326 -.092 1.168 0.294 0.032 -.586 0.512 0.232 0.096 0.07 0.044 0.015 0.25 0 1 0 -1 1 1 0 0 0;0.325 0.387 2.161 -.813 0.229 0.887 0.356 0.012 -.39 0.469 0.193 -.013 0.013 0.066 0.015 0.25 1 1 0 -1 1 1 0 0 0
0.401 -1.183 0.885 -.079 -.127 0.333 0.603 0.038 -.045 0.085 0.226 0.853 -.35 -.349 0 0.25 1 1 -1 1 -1 0 0 1 0;0.55 -1.243 0.74 -.052 -.112 0.241 0.605 0.041 -.043 0.064 0.225 0.915 -.323 -.375 0 0.25 1 1 -1 1 -1 0 0 1 0;0.675 -1.279 0.579 -.046 -.095 0.143 0.612 0.047 -.034 0.05 0.224 0.959 -.3 -.396 0 0.25 1 1 0 -1 0 -1 0 1 0;0.745 -1.308 0.425 -.047 -.079 0.069 0.618 0.047 -.032 0.039 0.221 0.984 -.289 -.406 0 0.25 1 1 0 -1 0 -1 0 1 0;0.776 -1.329 0.29 -.059 -.054 -.002 0.627 0.036 -.015 0.033 0.216 0.996 -.286 -.41 0 0.25 1 1 0 -1 0 -1 0 1 0;0.791 -1.34 0.176 -.066 -.028 -.036 0.631 0.023 -.018 0.029 0.21 1 -.286 -.41 0 0.25 1 1 -1 1 -1 1 0 1 0;0.831 -1.316 0.137 -.071 0.018 -.088 0.634 0.01 0.009 0.03 0.203 1 -.277 -.416 0 0.25 1 1 -1 1 -1 1 0 1 0;0.892 -1.269 0.109 -.078 0.057 -.098 0.636 0.012 0.003 0.03 0.194 1 -.26 -.427 0 0.25 1 1 -1 1 -1 1 0 1 0;0.958 -1.208 0.102 -.087 0.089 -.118 0.638 0.021 0.009 0.032 0.184 1 -.24 -.438 0 0.25 1 1 0 -1 0 0 0 1 0;0.988 -1.164 0.122 -.158 0.093 0.044 0.642 0.028 0.011 0.033 0.19 1 -.23 -.444 0 0.25 1 1 0 -1 0 0 0 1 0;0.997 -1.135 0.136 -.167 0.114 0.033 0.646 0.023 0.011 0.033 0.194 1 -.226 -.446 0 0.25 1 1 0 -1 0 0 0 1 0;0.995 -1.112 0.144 -.175 0.131 0.02 0.65 0.016 0.011 0.034 0.197 1 -.227 -.446 0 0.25 1 1 0 -1 0 1 0 1 0;0.988 -1.094 0.149 -.183 0.143 0.006 0.655 0.011 0.011 0.034 0.199 1 -.23 -.444 0 0.25 1 1 0 -1 0 1 0 1 0;0.976 -1.077 0.151 -.189 0.15 -.008 0.659 0.007 0.011 0.034 0.199 1 -.233 -.442 0 0.25 1 1 0 -1 0 1 0 1 0;0.963 -1.062 0.151 -.196 0.155 -.022 0.663 0.004 0.011 0.034 0.198 1 -.238 -.44 0 0.25 1 1 0 -1 0 1 0 1 0;0.948 -1.047 0.149 -.201 0.158 -.036 0.667 0.003 0.011 0.034 0.195 1 -.243 -.437 0 0.25 1 1 0 -1 0 1 0 1 0;0.931 -1.033 0.146 -.207 0.16 -.051 0.67 0.002 0.011 0.034 0.191 1 -.248 -.434 0 0.25 1 1 0 -1 0 1 0 1 0;0.914 -1.019 0.141 -.212 0.161 -.065 0.674 0.001 0.011 0.034 0.185 1 -.253 -.431 0 0.25 1 1 0 -1 0 1 0 1 0;0.894 -1.006 0.143 -.254 0.153 0.022 0.677 0.001 0.011 0.034 0.188 1 -.259 -.428 0.25 0.25 1 1 0 0 0 1 0 1 0;0.871 -.993 0.144 -.281 0.153 0.007 0.697 0 0.012 0.034 0.19 1 -.264 -.425 0.247 0.25 1 1 0 0 0 1 0 1 0;0.847 -.98 0.144 -.305 0.154 -.008 0.715 0 0.012 0.034 0.19 1 -.269 -.421 0.244 0.25 1 1 0 0 0 1 0 1 0;0.808 -.979 0.143 -.323 0.137 -.022 0.73 0.006 0.012 0.034 0.189 1 -.28 -.414 0.242 0.25 1 1 1 -1 1 1 0 1 0;0.742 -.998 0.14 -.339 0.123 -.037 0.745 -.001 0.012 0.034 0.187 1 -.3 -.4 0.239 0.25 1 1 1 -1 1 1 0 1 0;0.661 -1.025 0.139 -.375 0.102 0.008 0.76 -.014 0.013 0.034 0.187 1 -.325 -.38 0.236 0.25 1 1 1 -1 1 1 0 1 0;0.582 -1.045 0.138 -.393 0.097 -.007 0.775 -.031 0.013 0.034 0.187 1 -.346 -.361 0.233 0.25 1 1 0 0 0 0 0 1 1;0.519 -1.053 0.136 -.413 0.085 -.022 0.79 -.036 0.013 0.034 0.186 1 -.36 -.347 0.231 0.25 1 1 0 0 0 0 0 1 1;0.465 -1.055 0.135 -.44 0.078 -.004 0.802 -.039 0.014 0.034 0.187 1 -.37 -.337 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.442 -1.042 0.134 -.439 0.078 -.018 0.8 -.033 0.014 0.034 0.186 1 -.369 -.338 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.446 -1.018 0.134 -.449 0.073 -.008 0.799 -.011 0.014 0.034 0.186 1 -.359 -.348 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.464 -.986 0.134 -.457 0.076 -.008 0.798 0.012 0.013 0.034 0.186 1 -.343 -.364 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.489 -.948 0.135 -.465 0.089 -.008 0.795 0.031 0.013 0.034 0.186 1 -.323 -.382 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.515 -.903 0.135 -.476 0.112 -.008 0.79 0.044 0.013 0.034 0.186 1 -.3 -.4 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.526 -.862 0.136 -.488 0.129 -.008 0.787 0.055 0.013 0.034 0.186 1 -.281 -.414 0.228 0.25 1 1 0 0 0 0 0 0 0;0.514 -.832 0.136 -.498 0.155 -.008 0.786 0.048 0.013 0.034 0.186 1 -.271 -.42 0.228 0.25 1 1 0 0 0 0 0 0 0;0.489 -.807 0.135 -.507 0.18 -.009 0.785 0.036 0.013 0.034 0.186 1 -.268 -.422 0.228 0.25 1 1 0 0 0 0 0 0 0;0.456 -.785 0.135 -.514 0.199 -.009 0.784 0.025 0.013 0.034 0.186 1 -.267 -.423 0.228 0.25 1 1 0 0 0 0 0 0 0;0.428 -.759 0.134 -.521 0.225 -.009 0.782 0.011 0.013 0.034 0.186 1 -.264 -.425 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.415 -.722 0.134 -.534 0.24 -.009 0.78 0.014 0.013 0.034 0.186 1 -.252 -.432 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.406 -.679 0.133 -.55 0.253 -.009 0.778 0.022 0.013 0.034 0.186 1 -.234 -.442 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.398 -.633 0.133 -.568 0.267 -.01 0.775 0.03 0.013 0.034 0.186 1 -.213 -.452 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.388 -.585 0.133 -.587 0.284 -.01 0.771 0.036 0.013 0.034 0.186 1 -.19 -.462 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.374 -.535 0.133 -.609 0.302 -.01 0.767 0.04 0.013 0.034 0.186 1 -.166 -.472 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.357 -.484 0.133 -.631 0.321 -.011 0.763 0.044 0.013 0.034 0.186 1 -.14 -.48 0.228 0.25 1 1 -1 0 -1 0 0 0 0;0.334 -.432 0.132 -.655 0.339 -.011 0.758 0.046 0.013 0.034 0.186 1 -.113 -.487 0.228 0.25 1 1 -1 0 -1 -1 0 1 0;0.305 -.38 0.132 -.702 0.356 -.012 0.769 0.048 0.013 0.034 0.186 1 -.086 -.493 0.226 0.25 1 1 -1 0 -1 -1 0 1 0;0.269 -.33 0.131 -.75 0.37 -.012 0.781 0.049 0.013 0.034 0.186 1 -.058 -.497 0.223 0.25 1 1 -1 0 -1 -1 0 1 0;0.225 -.28 0.131 -.799 0.382 -.013 0.792 0.051 0.013 0.034 0.186 1 -.031 -.499 0.22 0.25 1 1 -1 0 -1 -1 0 1 0;0.174 -.233 0.13 -.848 0.391 -.014 0.804 0.053 0.013 0.034 0.186 1 -.003 -.5 0.217 0.25 1 1 -1 0 -1 1 0 1 0;0.12 -.199 0.134 -.328 -.455 0.335 0.779 0.083 -.005 0.033 0.191 1 0.02 -.5 0.215 0.25 1 1 -1 0 -1 1 0 1 0;0.101 -.228 0.159 -.328 -.382 0.286 0.789 0.051 0.02 0.033 0.222 1 0.034 -.499 0.212 0.25 1 1 -1 0 -1 1 0 1 0;0.087 -.251 0.183 -.328 -.33 0.27 0.801 0.043 0.02 0.033 0.25 1 0.055 -.497 0.209 0.25 1 1 -1 0 -1 1 0 1 0;0.073 -.273 0.205 -.322 -.307 0.257 0.805 0.053 0.018 0.033 0.278 1 0.071 -.495 0.208 0.25 1 1 1 0 1 0 0 0 0;0.046 -.297 0.226 -.32 -.293 0.244 0.804 0.042 0.017 0.034 0.303 1 0.064 -.496 0.208 0.25 1 1 1 0 1 0 0 0 0;0.011 -.322 0.245 -.328 -.283 0.23 0.804 0.019 0.015 0.034 0.328 1 0.043 -.498 0.208 0.25 1 1 1 0 1 0 0 0 0;-.027 -.345 0.263 -.328 -.271 0.216 0.798 -.007 0.014 0.034 0.351 1 0.02 -.5 0.208 0.25 1 0 0 0 0 1 0 0 0;-.06 -.367 0.28 -.322 -.275 0.202 0.789 -.014 0.014 0.034 0.372 1 0.005 -.5 0.208 0.25 1 0 0 0 0 1 0 0 0;-.09 -.39 0.297 -.313 -.284 0.188 0.78 -.012 0.013 0.034 0.392 1 -.006 -.5 0.208 0.25 1 0 0 0 0 1 0 0 0;-.118 -.414 0.311 -.309 -.291 0.173 0.776 -.009 0.013 0.034 0.41 1 -.016 -.5 0.208 0.25 1 -1 0 0 0 0 0 0 1;-.145 -.438 0.325 -.311 -.296 0.159 0.776 -.007 0.013 0.034 0.427 1 -.024 -.499 0.208 0.25 1 -1 0 0 0 0 0 0 1;-.172 -.462 0.338 -.312 -.299 0.144 0.776 -.006 0.013 0.034 0.443 1 -.032 -.499 0.208 0.25 1 -1 0 0 0 0 0 0 1;-.198 -.487 0.349 -.309 -.296 0.13 0.773 -.008 0.013 0.034 0.457 1 -.038 -.499 0.208 0.25 1 0 -1 1 -1 -1 0 0 0;-.212 -.516 0.359 -.291 -.281 0.115 0.764 -.006 0.013 0.034 0.469 1 -.034 -.499 0.208 0.25 1 0 -1 1 -1 -1 0 0 0;-.211 -.547 0.368 -.267 -.267 0.101 0.755 0.008 0.013 0.034 0.48 1 -.018 -.5 0.208 0.25 1 0 -1 1 -1 -1 0 0 0;-.199 -.58 0.376 -.246 -.248 0.087 0.75 0.027 0.013 0.034 0.49 1 0.006 -.5 0.208 0.25 1 0 -1 0 -1 0 0 0 1;-.175 -.613 0.384 -.226 -.229 0.073 0.744 0.054 0.013 0.034 0.498 1 0.035 -.499 0.208 0.25 1 0 -1 0 -1 0 0 0 1;-.143 -.643 0.39 -.206 -.214 0.059 0.736 0.09 0.012 0.034 0.505 1 0.069 -.495 0.208 0.25 1 0 -1 0 -1 0 0 0 1;-.102 -.67 0.395 -.18 -.199 0.045 0.72 0.129 0.012 0.034 0.51 1 0.105 -.489 0.208 0.25 1 0 -1 -1 -1 -1 0 0 0;-.054 -.692 0.399 -.151 -.169 0.031 0.698 0.16 0.012 0.034 0.514 1 0.143 -.479 0.208 0.25 1 0 -1 -1 -1 -1 0 0 0;0.002 -.705 0.402 -.124 -.123 0.017 0.671 0.181 0.011 0.034 0.517 1 0.183 -.465 0.208 0.25 1 0 -1 -1 -1 -1 0 0 0;0.063 -.709 0.404 -.111 -.062 0.002 0.649 0.192 0.011 0.034 0.518 1 0.223 -.447 0.208 0.25 1 1 -1 0 -1 0 0 0 0;0.128 -.699 0.405 -.107 0.012 -.012 0.627 0.195 0.011 0.034 0.517 1 0.264 -.425 0.208 0.25 1 1 -1 0 -1 0 0 0 0;0.194 -.676 0.404 -.111 0.094 -.026 0.605 0.191 0.01 0.034 0.515 1 0.304 -.397 0.208 0.25 1 1 -1 0 -1 0 0 0 0;0.253 -.639 0.402 -.141 0.172 -.041 0.596 0.187 0.01 0.034 0.512 1 0.341 -.366 0.206 0.25 1 1 0 -1 0 0 0 1 0;0.293 -.596 0.399 -.189 0.244 -.056 0.603 0.173 0.01 0.034 0.507 1 0.368 -.338 0.203 0.25 1 1 0 -1 0 0 0 1 0;0.314 -.55 0.395 -.238 0.317 -.072 0.614 0.149 0.01 0.034 0.501 1 0.388 -.316 0.201 0.25 1 1 0 -1 0 0 0 1 0;0.319 -.504 0.388 -.285 0.378 -.087 0.628 0.124 0.01 0.034 0.493 1 0.401 -.299 0.198 0.25 1 1 1 -1 1 -1 0 1 0;0.298 -.467 0.38 -.316 0.42 -.102 0.648 0.096 0.011 0.034 0.484 1 0.401 -.299 0.195 0.25 1 1 1 -1 1 -1 0 1 0;0.259 -.437 0.371 -.333 0.457 -.117 0.67 0.057 0.011 0.034 0.474 1 0.391 -.312 0.192 0.25 1 1 1 -1 1 -1 0 1 0;0.213 -.409 0.36 -.329 0.483 -.131 0.684 0.019 0.012 0.034 0.462 1 0.374 -.332 0.19 0.25 1 0 0 -1 0 -1 0 0 0;0.176 -.373 0.348 -.304 0.499 -.145 0.676 -.005 0.012 0.034 0.448 1 0.362 -.345 0.19 0.25 1 0 0 -1 0 -1 0 0 0;0.146 -.334 0.335 -.286 0.496 -.159 0.667 -.01 0.011 0.034 0.433 1 0.354 -.353 0.19 0.25 1 0 0 -1 0 -1 0 0 0;0.121 -.294 0.321 -.27 0.489 -.173 0.658 -.009 0.011 0.034 0.417 1 0.348 -.359 0.19 0.25 1 0 0 -1 0 -1 0 0 0;0.098 -.254 0.306 -.257 0.483 -.187 0.649 -.006 0.011 0.034 0.399 1 0.343 -.364 0.19 0.25 1 0 0 -1 0 -1 0 0 0;0.076 -.215 0.29 -.244 0.478 -.201 0.64 -.004 0.011 0.034 0.38 1 0.339 -.368 0.19 0.25 1 0 0 -1 0 1 0 0 0;0.056 -.175 0.272 -.232 0.474 -.215 0.632 -.003 0.011 0.034 0.36 1 0.335 -.371 0.19 0.25 1 0 0 -1 0 1 0 0 0;0.037 -.136 0.254 -.221 0.472 -.229 0.623 -.002 0.011 0.034 0.338 1 0.331 -.374 0.19 0.25 1 0 0 -1 0 1 0 0 0;0.02 -.097 0.234 -.209 0.47 -.243 0.614 -.001 0.01 0.034 0.314 1 0.328 -.377 0.19 0.25 1 0 0 -1 0 1 0 0 0;0.004 -.058 0.213 -.14 0.452 -.256 0.566 0.006 0.01 0.034 0.29 1 0.32 -.384 0.19 0.25 1 -1 1 0 1 0 0 0 0;-.006 -.038 0.217 -.072 0.099 0.231 0.509 0.016 0.002 0.033 0.293 1 0.303 -.398 0.19 0.25 1 -1 1 0 1 0 0 0 0;-.009 -.031 0.235 0.013 0.081 0.204 0.449 0.007 0.011 0.033 0.315 1 0.28 -.414 0.19 0.25 1 1 1 0 1 0 0 0 0
0.612 -.082 -.452 0.245 -.006 -.284 0.355 -.043 0.26 0.192 0.998 -.746 0.43 0.198 0.159 0 0 1 0 -1 -1 0 1 1 0;0.633 -.18 -.445 0.219 -.065 -.273 0.369 0.026 0.268 0.192 1.031 -.625 0.427 0.236 0.156 0 0 1 0 -1 -1 0 1 1 0;0.592 -.135 -.537 0.199 0.031 -.109 0.381 -.062 0.089 0.212 1.061 -.746 0.445 0.211 0.153 0 0 1 0 -1 -1 0 1 1 0;0.53 -.226 -.591 0.165 0.026 -.113 0.399 -.071 0.041 0.23 1.091 -.709 0.457 0.204 0.151 0 0 1 0 -1 -1 -1 1 1 0;0.503 -.347 -.576 0.134 0.001 -.125 0.415 -.06 0.036 0.247 1.118 -.583 0.456 0.194 0.148 0 0 1 0 -1 -1 -1 0 1 0;0.49 -.448 -.536 0.104 -.022 -.128 0.432 -.043 0.032 0.263 1.145 -.443 0.45 0.178 0.145 0 0 1 0 -1 -1 -1 0 1 0;0.485 -.537 -.474 0.076 -.044 -.125 0.449 -.022 0.026 0.278 1.169 -.286 0.441 0.157 0.142 0 0 1 0 -1 -1 -1 0 1 0;0.489 -.61 -.394 0.049 -.065 -.117 0.465 0.002 0.016 0.293 1.193 -.119 0.431 0.131 0.14 0 0 1 0 -1 -1 -1 0 1 0;0.502 -.665 -.3 0.024 -.084 -.104 0.48 0.028 0.001 0.306 1.215 0.051 0.42 0.101 0.137 0 0 1 0 -1 -1 -1 0 1 0;0.523 -.699 -.194 0.001 -.101 -.087 0.493 0.055 -.019 0.319 1.235 0.218 0.41 0.067 0.134 0 0 1 0 -1 -1 -1 0 1 0;0.551 -.709 -.083 -.019 -.116 -.067 0.503 0.081 -.043 0.331 1.254 0.375 0.401 0.031 0.131 0 0 1 0 -1 -1 -1 0 0 0;0.584 -.696 0.031 -.016 -.127 -.045 0.495 0.105 -.073 0.341 1.271 0.515 0.394 -.005 0.131 0 0 1 0 -1 -1 -1 0 0 0;0.622 -.657 0.142 -.012 -.133 -.021 0.484 0.124 -.106 0.351 1.288 0.635 0.39 -.041 0.131 0 0 1 0 1 -1 -1 0 0 0;0.662 -.595 0.244 -.006 -.136 0.003 0.47 0.137 -.142 0.359 1.302 0.729 0.388 -.075 0.131 0 0 1 0 1 -1 -1 0 0 0;0.705 -.512 0.326 0.001 -.133 0.027 0.453 0.143 -.187 0.365 1.315 0.787 0.385 -.106 0.131 0 0 1 0 1 -1 -1 0 0 0;0.749 -.412 0.383 0.01 -.126 0.049 0.431 0.139 -.235 0.371 1.327 0.808 0.382 -.134 0.131 0 0 1 0 1 -1 -1 0 0 0;0.793 -.3 0.414 0.019 -.115 0.069 0.404 0.125 -.285 0.374 1.337 0.791 0.378 -.16 0.131 0 0 1 0 1 -1 0 0 1 0;0.835 -.186 0.411 0.007 -.103 0.085 0.389 0.108 -.333 0.378 1.346 0.74 0.375 -.177 0.128 0 0 1 0 1 -1 0 0 1 0;0.874 -.072 0.376 -.002 -.092 0.098 0.367 0.094 -.379 0.381 1.353 0.661 0.37 -.183 0.126 0 0 1 0 1 -1 1 0 1 0;0.903 0.034 0.313 -.009 -.085 0.106 0.335 0.091 -.423 0.385 1.359 0.573 0.364 -.175 0.123 0 0 1 0 0 0 1 0 1 0;0.917 0.123 0.244 -.016 -.083 0.111 0.299 0.103 -.458 0.389 1.363 0.503 0.355 -.152 0.12 0 0 1 0 0 0 1 0 1 0;0.917 0.195 0.189 -.024 -.087 0.111 0.265 0.13 -.482 0.393 1.366 0.463 0.344 -.119 0.117 0 0 1 0 -1 0 1 0 1 0;0.906 0.253 0.154 -.034 -.095 0.109 0.233 0.171 -.494 0.397 1.368 0.454 0.331 -.075 0.115 0 0 1 0 0 1 1 0 1 0;0.89 0.301 0.132 -.044 -.106 0.105 0.202 0.215 -.498 0.401 1.368 0.462 0.316 -.028 0.112 0 0 1 0 0 0 0 0 1 0;0.87 0.346 0.115 -.055 -.116 0.102 0.171 0.251 -.499 0.405 1.366 0.469 0.298 0.013 0.109 0 0 1 0 0 0 0 0 1 0;0.847 0.384 0.102 -.066 -.126 0.099 0.142 0.279 -.498 0.409 1.363 0.475 0.28 0.049 0.106 0 0 1 0 0 1 0 0 1 0;0.823 0.414 0.092 -.079 -.134 0.097 0.118 0.3 -.496 0.413 1.359 0.479 0.261 0.078 0.103 0 0 1 0 0 1 0 0 1 0;0.802 0.434 0.079 -.092 -.142 0.097 0.094 0.315 -.495 0.417 1.353 0.478 0.241 0.101 0.101 0 0 1 0 1 1 0 0 1 0;0.782 0.445 0.06 -.106 -.148 0.098 0.069 0.326 -.494 0.421 1.346 0.47 0.218 0.119 0.098 0 0 1 0 0 1 0 0 1 0;0.765 0.449 0.039 -.121 -.154 0.101 0.047 0.333 -.494 0.424 1.338 0.458 0.195 0.133 0.095 0 0 1 0 1 1 0 0 1 0;0.75 0.445 0.007 -.136 -.158 0.107 0.021 0.337 -.494 0.428 1.328 0.435 0.166 0.142 0.092 0 0 1 0 0 0 0 0 1 0;0.733 0.439 -.022 -.15 -.162 0.113 -.003 0.34 -.493 0.431 1.316 0.409 0.139 0.15 0.09 0 0 1 0 1 1 0 0 1 0;0.715 0.429 -.056 -.165 -.165 0.123 -.027 0.34 -.491 0.435 1.303 0.376 0.109 0.155 0.087 0 0 1 0 0 0 0 0 1 0;0.695 0.417 -.089 -.179 -.167 0.133 -.052 0.34 -.487 0.438 1.289 0.339 0.079 0.159 0.084 0 0 1 0 0 1 0 0 1 0;0.675 0.4 -.117 -.194 -.167 0.144 -.07 0.338 -.483 0.442 1.273 0.304 0.052 0.162 0.081 0 0 1 0 0 0 0 0 1 0;0.655 0.38 -.14 -.21 -.167 0.155 -.085 0.337 -.478 0.446 1.256 0.269 0.029 0.164 0.078 0 0 1 0 0 0 1 0 1 0;0.632 0.366 -.148 -.227 -.171 0.161 -.097 0.347 -.465 0.45 1.237 0.253 0.008 0.177 0.076 0 0 1 0 0 0 1 0 1 0;0.608 0.356 -.139 -.244 -.18 0.161 -.106 0.372 -.438 0.454 1.217 0.26 -.01 0.207 0.073 0 0 1 0 0 0 0 0 1 0;0.584 0.345 -.126 -.261 -.19 0.159 -.112 0.397 -.408 0.459 1.196 0.271 -.026 0.238 0.07 0 0 1 0 0 1 1 0 1 0;0.561 0.331 -.106 -.281 -.201 0.153 -.112 0.427 -.37 0.464 1.173 0.29 -.037 0.273 0.067 0 0 1 0 0 0 1 0 1 0;0.539 0.315 -.077 -.302 -.213 0.14 -.108 0.463 -.319 0.47 1.149 0.322 -.045 0.318 0.065 0 0 1 0 0 0 1 0 1 0;0.515 0.296 -.041 -.325 -.226 0.12 -.101 0.499 -.253 0.476 1.123 0.36 -.049 0.367 0.062 0 0 1 0 -1 1 0 0 1 0;0.493 0.269 -.006 -.35 -.233 0.098 -.086 0.525 -.188 0.482 1.096 0.395 -.046 0.407 0.059 0 0 1 0 0 0 0 0 1 0;0.469 0.237 0.022 -.378 -.235 0.078 -.067 0.541 -.131 0.489 1.067 0.419 -.038 0.437 0.056 0 0 1 0 -1 0 0 0 1 0;0.441 0.203 0.045 -.406 -.232 0.059 -.047 0.55 -.084 0.496 1.037 0.439 -.028 0.457 0.053 0 0 1 0 -1 0 0 0 1 0;0.41 0.17 0.067 -.434 -.228 0.037 -.026 0.553 -.044 0.504 1.006 0.462 -.015 0.472 0.051 0 0 1 0 -1 -1 0 0 1 0;0.373 0.141 0.088 -.461 -.223 0.013 -.009 0.553 -.012 0.513 0.973 0.491 -.004 0.481 0.048 0 0 1 0 1 1 -1 0 1 0;0.334 0.113 0.098 -.488 -.216 -.002 0.009 0.552 0.001 0.522 0.939 0.51 0.008 0.485 0.045 0 0 1 0 0 0 -1 0 0 0;0.294 0.09 0.1 -.493 -.206 -.005 0.012 0.551 -.012 0.531 0.903 0.518 0.021 0.482 0.045 0 0 1 0 1 0 -1 0 0 0;0.266 0.069 0.1 0.18 0.039 0.143 -.022 0.546 -.053 0.536 0.878 0.513 0.038 0.475 0.045 0 0 1 0 1 -1 -1 0 1 0;0.288 0.058 0.102 0.162 0.033 0.137 0.02 0.542 -.08 0.537 0.902 0.487 0.066 0.464 0.042 0 0 1 0 1 -1 -1 0 1 0;0.307 0.052 0.097 0.146 0.033 0.128 0.054 0.532 -.127 0.539 0.923 0.447 0.085 0.444 0.04 0 0 1 0 1 -1 0 0 1 0;0.326 0.047 0.086 0.13 0.036 0.118 0.077 0.517 -.176 0.541 0.943 0.395 0.093 0.421 0.037 0 0 1 0 1 0 0 0 1 0;0.343 0.042 0.07 0.116 0.038 0.108 0.091 0.5 -.22 0.544 0.962 0.33 0.092 0.397 0.034 0 0 1 0 1 1 0 0 1 0;0.358 0.033 0.047 0.102 0.038 0.097 0.101 0.482 -.258 0.548 0.979 0.25 0.085 0.374 0.031 0 0 1 0 1 1 0 1 1 0;0.371 0.017 0.019 0.089 0.037 0.087 0.108 0.463 -.293 0.553 0.994 0.158 0.073 0.351 0.028 0 0 1 0 0 0 -1 1 1 0;0.378 -.001 -.011 0.075 0.037 0.077 0.111 0.437 -.335 0.558 1.008 0.069 0.058 0.321 0.026 0 0 1 0 -1 0 0 1 1 0;0.381 -.02 -.035 0.06 0.038 0.069 0.111 0.407 -.375 0.565 1.021 -.005 0.041 0.288 0.023 0 0 1 0 -1 0 -1 1 1 0;0.38 -.039 -.054 0.042 0.041 0.063 0.11 0.369 -.415 0.572 1.032 -.058 0.025 0.247 0.02 0 0 1 0 -1 -1 -1 1 1 0;0.378 -.059 -.064 0.024 0.046 0.057 0.107 0.317 -.459 0.581 1.042 -.086 0.008 0.192 0.017 0 0 1 0 -1 1 0 1 1 0;0.373 -.079 -.068 0.005 0.051 0.052 0.108 0.263 -.495 0.59 1.05 -.096 -.005 0.135 0.015 0 0 1 0 -1 -1 -1 1 1 0;0.366 -.098 -.063 -.015 0.057 0.046 0.111 0.2 -.525 0.599 1.057 -.082 -.016 0.072 0.012 0 0 1 0 0 -1 -1 1 1 0;0.359 -.113 -.052 -.036 0.063 0.039 0.113 0.125 -.55 0.61 1.062 -.048 -.028 -.004 0.009 0 0 1 0 0 0 -1 0 0 0;0.352 -.124 -.037 -.035 0.07 0.03 0.096 0.037 -.564 0.62 1.066 0 -.041 -.088 0.009 0 0 1 0 0 0 -1 0 0 0;0.346 -.132 -.018 -.035 0.075 0.018 0.077 -.061 -.564 0.629 1.069 0.06 -.056 -.178 0.009 0 0 1 0 0 -1 -1 0 0 0;0.34 -.133 0.002 -.035 0.078 0.005 0.058 -.16 -.546 0.636 1.07 0.128 -.071 -.265 0.009 0 0 1 0 1 0 -1 0 0 0;0.336 -.129 0.019 -.035 0.078 -.008 0.035 -.254 -.51 0.642 1.069 0.188 -.087 -.342 0.009 0 0 1 0 0 0 0 0 0 0;0.332 -.122 0.03 -.036 0.077 -.019 0.011 -.33 -.465 0.647 1.067 0.234 -.103 -.398 0.009 0 0 1 0 0 0 -1 0 0 0;0.329 -.114 0.04 -.037 0.074 -.03 -.011 -.397 -.408 0.65 1.064 0.276 -.117 -.441 0.009 0 0 1 0 0 -1 -1 0 0 0;0.326 -.101 0.05 -.039 0.068 -.041 -.029 -.461 -.333 0.652 1.059 0.319 -.127 -.471 0.009 0 0 1 0 1 -1 1 0 0 0;0.324 -.087 0.05 -.042 0.062 -.049 -.043 -.5 -.269 0.653 1.053 0.335 -.131 -.482 0.009 0 0 1 0 0 0 1 0 0 0;0.323 -.075 0.042 -.046 0.058 -.052 -.055 -.517 -.231 0.653 1.045 0.325 -.131 -.482 0.009 0 0 1 0 0 -1 -1 0 0 0;0.321 -.062 0.034 -.049 0.054 -.054 -.061 -.532 -.192 0.651 1.036 0.315 -.126 -.476 0.009 0 0 1 0 0 0 -1 0 0 0;0.319 -.049 0.027 -.053 0.048 -.058 -.065 -.549 -.137 0.648 1.026 0.309 -.119 -.459 0.009 0 0 1 0 0 0 -1 0 0 0;0.315 -.037 0.02 -.057 0.04 -.062 -.066 -.562 -.066 0.643 1.014 0.301 -.112 -.426 0.009 0 0 1 0 0 0 1 0 0 0;0.311 -.027 0.011 -.06 0.033 -.065 -.067 -.566 -.012 0.638 1.001 0.287 -.105 -.387 0.009 0 0 1 0 0 0 1 0 0 0;0.307 -.019 0.003 -.063 0.028 -.066 -.068 -.566 0.029 0.631 0.986 0.274 -.1 -.345 0.009 0 0 1 0 -1 0 -1 0 0 0;0.302 -.011 -.003 -.065 0.021 -.068 -.066 -.562 0.085 0.622 0.97 0.266 -.098 -.283 0.009 0 0 1 0 0 -1 -1 0 0 0;0.296 -.003 -.009 -.067 0.013 -.07 -.061 -.553 0.137 0.613 0.952 0.254 -.096 -.212 0.009 0 0 1 0 0 0 1 0 0 0;0.291 0.003 -.015 -.068 0.007 -.07 -.058 -.544 0.175 0.602 0.933 0.246 -.1 -.142 0.009 0 0 1 0 -1 0 -1 0 0 0;0.284 0.013 -.023 -.087 -.002 -.071 -.034 -.527 0.228 0.59 0.912 0.227 -.105 -.05 0.007 0 0 1 0 1 0 -1 0 1 0;0.275 0.016 -.03 -.11 -.01 -.07 -.016 -.506 0.275 0.58 0.89 0.206 -.117 0.047 0.004 0 0 1 0 -1 0 1 0 1 0;0.276 0.018 -.044 0.022 -.034 -.165 -.006 -.492 0.308 0.569 0.877 0.19 -.131 0.13 0.001 0 0 1 0 -1 -1 0 0 1 0;0.277 0.022 -.058 0.017 -.038 -.164 0.004 -.483 0.324 0.558 0.864 0.182 -.15 0.2 0.001 0 0 1 0 1 -1 1 0 0 0;0.276 0.032 -.074 0.015 -.035 -.165 0.02 -.489 0.318 0.546 0.849 0.174 -.168 0.245 0.001 0 0 1 0 1 -1 1 0 0 0;0.273 0.048 -.093 0.011 -.026 -.167 0.045 -.506 0.291 0.532 0.832 0.169 -.186 0.269 0.001 0 0 1 0 1 -1 1 0 0 0;0.266 0.072 -.113 0.004 -.011 -.169 0.08 -.528 0.245 0.517 0.814 0.167 -.202 0.275 0.001 0 0 1 0 1 -1 1 0 0 0;0.253 0.104 -.131 -.007 0.008 -.169 0.123 -.549 0.179 0.501 0.795 0.17 -.218 0.263 0.001 0 0 1 0 1 -1 1 0 0 0;0.232 0.144 -.144 -.021 0.029 -.165 0.17 -.56 0.094 0.483 0.774 0.182 -.23 0.235 0.001 0 0 1 0 0.764 -1 1 0 0 0;0.205 0.19 -.147 -.037 0.052 -.157 0.217 -.555 -.004 0.464 0.752 0.211 -.242 0.192 0.001 0 0 1 0 -.598 -1 1 0 0 0
0.752 -.48 0.542 -.078 0.175 -.006 1.064 -.063 -.432 0.453 1.29 0.983 0.185 -.457 0.001 0 0 1 0 0.118 -.291 0.008 0 0 0;0.733 -.453 0.568 -.077 0.174 -.013 1.071 -.065 -.413 0.417 1.25 0.988 0.162 -.468 0.001 0 0 1 0 0.126 -.228 0 0 0 0;0.716 -.426 0.59 -.075 0.173 -.018 1.077 -.064 -.398 0.38 1.209 0.992 0.138 -.478 0.001 0 0 1 0 0.126 -.173 0 0 0 0;0.702 -.4 0.606 -.074 0.172 -.023 1.081 -.061 -.386 0.341 1.167 0.994 0.111 -.486 0.001 0 0 1 0 0.118 -.118 0.008 0 0 0;0.689 -.374 0.619 -.073 0.171 -.027 1.085 -.056 -.378 0.302 1.123 0.996 0.083 -.492 0.001 0 0 1 0 0.11 -.079 0 0 0 0;0.53 -.346 0.637 -2.281 0.224 0.101 1.086 -.051 -.374 0.261 1.078 0.997 0.054 -.496 0.001 0 0 1 0 0.094 -.047 0 0 0 0;0.335 -.32 0.651 -2.279 0.207 0.074 1.088 -.045 -.371 0.218 1.032 0.998 0.023 -.499 0.001 0 0 1 0 0.079 -.024 0.008 0 0 0;0.142 -.297 0.66 -2.276 0.191 0.052 1.088 -.039 -.371 0.175 0.985 0.999 -.008 -.5 0.001 0 0 1 0 0.071 0 0 0 0 0;-.05 -.278 0.666 -2.273 0.176 0.034 1.087 -.033 -.373 0.13 0.936 0.999 -.039 -.498 0.001 0 0 1 0 0.055 0.008 0 0 0 0;-.242 -.262 0.668 -2.27 0.162 0.019 1.086 -.028 -.376 0.084 0.886 0.999 -.071 -.495 0.001 0 0 1 0 0.055 0.008 0 0 0 0;-.419 -.247 0.672 -2.247 0.143 -.133 1.064 -.016 -.263 0.043 0.835 0.999 -.103 -.489 0.001 0.25 1 0 1 -1 1 1 0 0 0;-.206 -.411 0.724 -1.657 -.035 -.095 0.516 0.086 0.027 0.071 0.782 0.859 -.081 -.491 0.001 0.25 1 0 1 -1 1 1 0 0 0;-.131 -.479 0.729 -1.472 -.1 0.132 0.379 0.092 0.026 0.107 0.728 0.704 -.073 -.49 0.001 0.25 1 0 1 -1 1 1 0 0 0;-.075 -.531 0.743 -1.355 -.155 0.362 0.324 0.097 -.007 0.14 0.673 0.539 -.072 -.49 0.001 0.25 1 1 1 0 1 0 0 0 0;-.015 -.535 0.797 -1.247 -.121 0.566 0.3 0.059 -.033 0.173 0.616 0.369 -.071 -.493 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.064 -.517 0.863 -1.13 -.088 0.734 0.287 0.018 -.052 0.207 0.557 0.2 -.052 -.497 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.134 -.496 0.926 -1.038 -.088 0.838 0.288 -.003 -.055 0.244 0.498 0.062 -.021 -.5 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.153 -.506 0.979 -.998 -.142 0.836 0.295 -.005 -.023 0.283 0.437 -.008 0.017 -.5 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.12 -.526 1.037 -.996 -.204 0.82 0.3 -.004 -.009 0.323 0.374 -.018 0.055 -.497 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.066 -.542 1.103 -1.006 -.253 0.793 0.304 -.005 0.005 0.363 0.31 -.006 0.093 -.491 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.012 -.56 1.17 -1.01 -.299 0.784 0.308 -.007 0.007 0.402 0.245 0.003 0.131 -.483 0.001 0.25 1 1 -1 0 -1 0 0 0 0;-.036 -.585 1.236 -1.008 -.347 0.78 0.312 -.008 0.007 0.441 0.179 0.009 0.168 -.471 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.009 -.583 1.29 -.001 0.013 0.632 0.316 -.009 0.006 0.479 0.221 0.012 0.204 -.456 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.051 -.576 1.343 -.023 0.041 0.632 0.321 -.009 0.006 0.517 0.26 0.013 0.24 -.439 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.092 -.564 1.397 -.047 0.066 0.632 0.326 -.01 0.006 0.553 0.296 0.013 0.274 -.418 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.13 -.546 1.451 -.072 0.09 0.632 0.331 -.01 0.006 0.588 0.332 0.013 0.307 -.395 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.166 -.523 1.504 -.098 0.111 0.631 0.337 -.011 0.006 0.62 0.365 0.012 0.338 -.369 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.197 -.496 1.557 -.126 0.13 0.63 0.343 -.011 0.006 0.651 0.398 0.011 0.366 -.34 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.224 -.465 1.61 -.154 0.146 0.629 0.35 -.011 0.006 0.68 0.428 0.01 0.393 -.31 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.246 -.43 1.663 -.184 0.16 0.628 0.357 -.011 0.006 0.706 0.458 0.009 0.416 -.277 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.262 -.392 1.717 -.215 0.171 0.627 0.365 -.011 0.005 0.729 0.486 0.008 0.438 -.242 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.26 -.339 1.774 -.246 0.184 0.629 0.37 -.01 0.004 0.75 0.512 0.002 0.456 -.206 0.001 0.25 1 1 -1 0 -1 0 0 0 0;0.229 -.297 1.833 -.276 0.185 0.634 0.37 -.006 0.002 0.767 0.537 0.005 0.47 -.171 0.001 0.25 0 1 -1 0 -1 0 0 0 0;0.158 -.269 1.893 -.312 0.181 0.634 0.369 -.004 0.007 0.781 0.56 0.016 0.479 -.141 0.001 0.25 0 1 -1 0 -1 0 0 0 0;0.05 -.242 1.951 -.355 0.178 0.63 0.368 -.005 0.014 0.793 0.582 0.025 0.483 -.116 0.001 0.25 0 0 0 0 0 -1 1 0 1;-.071 0.115 1.978 -.371 0.205 0.165 0.347 0.051 0.338 0.803 0.603 -.134 0.486 -.083 0.001 0 0 0 0 1 0 1 0 0 0;-.147 0.6 1.9 -.379 0.23 0.104 0.337 0.127 0.326 0.811 0.622 -.359 0.487 -.055 0.001 0 0 1 0 0 0 0 0 0 1;-.193 1.068 1.698 -.382 0.245 0.042 0.334 0.197 0.293 0.818 0.64 -.572 0.488 -.034 0.001 0 0 1 1 0 1 0 0 0 1;-.223 1.474 1.381 -.382 0.249 -.02 0.333 0.255 0.245 0.824 0.656 -.751 0.49 -.02 0.001 0 0 0 0 -1 0 0 1 0 1;-.252 1.788 0.969 -.377 0.247 -.102 0.329 0.294 0.2 0.827 0.67 -.884 0.491 -.009 0.001 0 0 0 0 -1 0 0 1 0 1;-.282 1.99 0.486 -.376 0.214 -.164 0.326 0.331 0.135 0.827 0.684 -.963 0.491 0 0.001 0 0 0 0 -1 0 0 1 0 1;-.313 2.062 -.035 -.378 0.167 -.2 0.326 0.354 0.052 0.826 0.695 -.983 0.492 0.006 0.001 0 0 0 0 -1 0 0 1 0 1;-.345 2 -.559 -.381 0.116 -.222 0.326 0.356 -.036 0.825 0.706 -.942 0.492 0.011 0.001 0 0 0 0 -1 0 0 0 0 0;-.377 1.807 -1.053 -.384 0.065 -.231 0.326 0.337 -.122 0.824 0.714 -.844 0.491 0.017 0.001 0 0 0 0 -1 0 0 0 0 0;-.409 1.493 -1.484 -.386 0.016 -.23 0.326 0.296 -.201 0.823 0.722 -.694 0.489 0.026 0.001 0 0 0 -1 -1 -1 0 0 0 0;-.447 1.078 -1.824 -.389 -.031 -.218 0.324 0.239 -.268 0.822 0.728 -.502 0.486 0.041 0.001 0 0 0 -1 -1 -1 0 0 0 0;-.487 0.587 -2.049 -.391 -.074 -.199 0.323 0.169 -.319 0.821 0.732 -.279 0.482 0.064 0.001 0 0 0 -1 -1 -1 0 0 0 0;-.522 0.052 -2.144 -.393 -.11 -.173 0.322 0.088 -.351 0.82 0.735 -.04 0.477 0.093 0.001 0 0 0 -1 -1 -1 0 0 0 0;-.553 -.493 -2.103 -.395 -.139 -.143 0.321 0.002 -.362 0.819 0.737 0.202 0.469 0.128 0.001 0 0 0 -1 -1 -1 0 0 0 0;-.579 -.998 -1.933 -.397 -.159 -.111 0.321 -.081 -.353 0.818 0.737 0.423 0.46 0.165 0.001 0 0 0 -1 -1 -1 1 0 0 0;-.599 -1.455 -1.642 -.399 -.174 -.077 0.323 -.16 -.323 0.817 0.736 0.622 0.448 0.205 0.001 0 0 1 -1 0 -1 0 0 0 1;-.616 -1.828 -1.247 -.401 -.183 -.043 0.326 -.23 -.276 0.816 0.733 0.783 0.434 0.243 0.001 0 0 0 -1 0 -1 1 0 0 0;-.628 -2.092 -.782 -.403 -.186 -.011 0.329 -.285 -.215 0.815 0.729 0.896 0.417 0.275 0.001 0 0 0 -1 0 -1 1 0 0 0;-.638 -2.24 -.265 -.404 -.185 0.02 0.332 -.324 -.142 0.813 0.723 0.959 0.398 0.298 0.001 0 0 0 -1 0 -1 1 0 0 0;-.647 -2.265 0.234 -.405 -.181 0.05 0.335 -.343 -.071 0.812 0.716 0.968 0.376 0.308 0.001 0 0 0 -1 0 -1 1 0 0 0;-.642 -2.245 0.518 -.402 -.18 0.072 0.338 -.346 -.039 0.81 0.708 0.952 0.35 0.323 0.001 0 0 0 -1 0 -1 1 0 0 0;-.613 -2.239 0.67 -.397 -.185 0.084 0.345 -.341 -.027 0.806 0.698 0.938 0.318 0.344 0.001 0 0 0 -1 0 -1 1 0 0 0;-.562 -2.267 0.711 -.39 -.198 0.087 0.355 -.331 -.032 0.801 0.686 0.934 0.28 0.373 0.001 0 0 0 -1 0 -1 1 0 0 0;-.484 -2.326 0.662 -.38 -.218 0.081 0.369 -.316 -.05 0.795 0.673 0.94 0.235 0.408 0.001 0 0 1 -1 0 -1 0 0 0 0;-.379 -2.389 0.595 -.374 -.241 0.074 0.389 -.295 -.07 0.786 0.659 0.948 0.183 0.439 0.001 0 0 1 -1 0 -1 1 0 1 0;-.247 -2.46 0.471 -.364 -.269 0.061 0.411 -.266 -.095 0.777 0.644 0.961 0.123 0.468 0 0 0 1 0 -1 0 -1 0 1 0;-.114 -2.505 0.426 -.347 -.293 0.055 0.427 -.239 -.111 0.767 0.626 0.965 0.063 0.483 0 0 0 1 0 -1 0 -1 0 1 0;0.012 -2.522 0.489 -.331 -.312 0.062 0.44 -.217 -.116 0.754 0.608 0.96 0.005 0.485 0 0 0 1 0 -1 0 -1 0 1 0;0.144 -2.529 0.568 -.312 -.33 0.072 0.453 -.195 -.121 0.741 0.588 0.952 -.054 0.48 0 0 0 1 -1 1 -1 1 0 1 0;0.293 -2.543 0.572 -.291 -.349 0.074 0.464 -.167 -.134 0.726 0.567 0.951 -.113 0.471 0 0 0 1 0 0 0 0 0 1 0;0.441 -2.553 0.555 -.268 -.368 0.073 0.473 -.138 -.148 0.71 0.544 0.953 -.168 0.457 0 0 0 1 -1 0 -1 1 0 1 0;0.608 -2.565 0.464 -.242 -.388 0.06 0.481 -.101 -.166 0.692 0.52 0.962 -.223 0.438 0 0 0 1 0 0 0 0 0 1 0;0.767 -2.565 0.379 -.217 -.405 0.049 0.486 -.064 -.181 0.673 0.494 0.97 -.272 0.413 0 0 0 1 0 0 0 0 0 1 0;0.916 -2.555 0.306 -.192 -.419 0.038 0.488 -.03 -.195 0.652 0.467 0.976 -.315 0.384 0 0 0 1 0 0 0 0 0 1 0;1.053 -2.539 0.243 -.169 -.43 0.029 0.488 0.002 -.208 0.63 0.438 0.98 -.352 0.353 0 0 0 1 1 0 1 0 0 1 0;1.169 -2.523 0.189 -.149 -.438 0.021 0.487 0.029 -.221 0.607 0.409 0.983 -.382 0.321 0 0 0 1 0 0 0 0 0 1 0;1.273 -2.507 0.142 -.13 -.445 0.014 0.485 0.053 -.232 0.582 0.377 0.986 -.407 0.29 0 0 0 1 1 0 1 0 0 1 0;1.358 -2.496 0.102 -.115 -.449 0.008 0.482 0.074 -.243 0.555 0.345 0.988 -.426 0.261 0 0 0 1 0 0 0 0 0 1 0;1.432 -2.489 0.067 -.102 -.452 0.003 0.479 0.091 -.254 0.527 0.311 0.99 -.442 0.233 0 0 0 1 1 0 1 0 0 1 0;1.487 -2.49 0.037 -.093 -.455 -.002 0.477 0.105 -.265 0.498 0.275 0.991 -.454 0.209 0 0 0 1 0 0 0 0 0 1 0;1.538 -2.493 0.01 -.084 -.456 -.005 0.474 0.117 -.276 0.467 0.238 0.992 -.464 0.186 0 0 0 1 0 0 0 0 0 1 0;1.585 -2.497 -.013 -.076 -.458 -.008 0.471 0.128 -.287 0.435 0.2 0.993 -.472 0.164 0 0 0 1 0 0 0 0 0 1 0;1.629 -2.498 -.005 -.104 -.365 0.622 0.468 0.139 -.298 0.402 0.194 0.993 -.479 0.143 0 0 0 1 0 0 0 0 0 1 0;1.664 -2.5 0.01 -.098 -.375 0.617 0.466 0.15 -.307 0.367 0.216 0.994 -.484 0.123 0 0 0 1 1 0 1 1 0 1 0;1.68 -2.516 -.025 -.095 -.396 0.604 0.464 0.164 -.314 0.33 0.237 0.997 -.488 0.108 0 0 0 1 0 0 0 -1 0 1 0;1.694 -2.535 0.001 -.093 -.402 0.601 0.463 0.17 -.324 0.292 0.257 0.997 -.491 0.094 0 0 0 1 0 0 0 1 0 1 0;1.707 -2.555 -.021 -.091 -.419 0.59 0.462 0.182 -.33 0.253 0.275 0.998 -.493 0.08 0 0 0 1 0 0 0 -1 0 1 0;1.718 -2.577 0.017 -.089 -.422 0.588 0.46 0.187 -.341 0.212 0.291 0.998 -.495 0.068 0 0 0 1 0 0 0 1 0 1 0;1.729 -2.601 0.006 -.088 -.435 0.578 0.459 0.197 -.348 0.17 0.307 0.998 -.496 0.055 0 0 0 1 0 0 0 -1 0 1 0;1.745 -2.622 0.054 -.085 -.435 0.579 0.458 0.201 -.359 0.127 0.32 0.998 -.497 0.043 0 0 0 1 -1 0 -1 1 0 1 0;1.78 -2.632 0.05 -.08 -.448 0.57 0.454 0.216 -.366 0.082 0.332 0.998 -.498 0.027 0 0 0 1 0 0 0 -1 0 1 0;1.798 -2.648 0.146 -.095 -.392 0.454 0.464 0.179 -.281 0.039 0.343 0.999 -.499 0.016 0 0 1 1 -1 1 -1 1 0 1 0;1.837 -2.634 0.255 -.108 -.257 0.104 0.474 0.086 -.012 0.025 0.352 1 -.5 0.001 0 0.25 1 1 -1 1 -1 1 0 1 0;1.942 -2.566 0.28 -.105 -.17 0.041 0.475 0.039 0.027 0.027 0.36 1 -.499 -.022 0 0.25 1 1 -1 1 -1 1 0 1 0;2.082 -2.456 0.297 -.105 -.113 0.033 0.479 0.02 0.024 0.03 0.367 1 -.497 -.051 0 0.25 1 1 0 -1 0 0 0 1 0
0.265 0.115 0.064 -.236 -.128 -.161 -.32 0.404 -.277 1.394 1.71 0.057 0.028 0.014 0.145 0 0 1 0 0 1 1 0 0 0;0.284 0.095 0.062 0.21 -.099 -.084 -.347 0.421 -.24 1.401 1.722 0.114 0.029 0.05 0.145 0 0 1 0 -1 -1 -1 0 1 0;0.302 0.077 0.061 0.185 -.099 -.089 -.326 0.434 -.217 1.407 1.734 0.158 0.036 0.076 0.142 0 0 1 0 -1 -1 -1 0 1 0;0.316 0.064 0.059 0.161 -.101 -.088 -.307 0.433 -.219 1.413 1.743 0.176 0.048 0.076 0.14 0 0 1 0 -1 -1 -1 0 1 0;0.327 0.056 0.06 0.14 -.104 -.08 -.289 0.419 -.243 1.42 1.752 0.175 0.066 0.057 0.137 0 0 1 0 -1 -1 -1 0 1 0;0.335 0.053 0.065 0.121 -.108 -.068 -.27 0.396 -.277 1.427 1.759 0.169 0.091 0.029 0.134 0 0 1 0 -1 -1 0 0 1 0;0.339 0.053 0.074 0.103 -.109 -.058 -.252 0.371 -.309 1.434 1.764 0.171 0.119 0.006 0.131 0 0 1 0 0 -1 0 0 1 0;0.342 0.056 0.083 0.085 -.109 -.049 -.237 0.345 -.334 1.441 1.768 0.172 0.144 -.011 0.128 0 0 1 0 1 -1 0 0 1 0;0.343 0.062 0.087 0.067 -.108 -.043 -.228 0.317 -.353 1.448 1.77 0.166 0.162 -.024 0.126 0 0 1 0 0 -1 0 0 1 0;0.343 0.072 0.09 0.05 -.107 -.038 -.223 0.288 -.369 1.455 1.771 0.159 0.178 -.031 0.123 0 0 1 0 0 -1 1 0 1 0;0.339 0.083 0.095 0.033 -.105 -.037 -.219 0.268 -.374 1.462 1.771 0.173 0.194 -.021 0.12 0 0 1 0 0 -1 1 0 1 0;0.333 0.093 0.102 0.018 -.102 -.041 -.217 0.26 -.369 1.469 1.769 0.219 0.207 0.009 0.117 0 0 1 0 0 -1 1 0 1 0;0.325 0.101 0.112 0.003 -.098 -.048 -.217 0.262 -.356 1.475 1.766 0.293 0.216 0.057 0.115 0 0 1 0 0 0 1 1 1 0;0.315 0.104 0.122 -.013 -.094 -.057 -.217 0.271 -.337 1.481 1.761 0.383 0.22 0.114 0.112 0 0 1 0 1 0 0 1 1 0;0.306 0.107 0.127 -.03 -.09 -.064 -.22 0.275 -.319 1.486 1.755 0.457 0.216 0.163 0.109 0 0 1 0 0 0 0 0 1 0;0.295 0.109 0.129 -.047 -.088 -.07 -.221 0.274 -.305 1.49 1.747 0.519 0.209 0.204 0.106 0 0 1 0 1 0 0 0 1 0;0.285 0.111 0.128 -.065 -.088 -.075 -.223 0.271 -.293 1.493 1.738 0.568 0.197 0.239 0.103 0 0 1 0 1 0 1 0 1 0;0.275 0.109 0.125 -.085 -.086 -.079 -.228 0.272 -.273 1.495 1.728 0.627 0.178 0.278 0.101 0 0 1 0 1 0 1 0 1 0;0.265 0.105 0.118 -.107 -.084 -.083 -.234 0.276 -.248 1.496 1.716 0.69 0.154 0.319 0.098 0 0 1 0 1 0 -1 0 1 0;0.266 0.105 0.104 0.145 -.023 -.052 -.26 0.266 -.229 1.495 1.706 0.722 0.125 0.342 0.095 0 0 1 0 0 0 1 0 1 0;0.279 0.105 0.091 0.119 -.015 -.06 -.265 0.266 -.203 1.493 1.7 0.763 0.097 0.369 0.092 0 0 1 0 -1 0 -1 0 1 0;0.288 0.11 0.076 0.093 -.01 -.065 -.266 0.259 -.189 1.489 1.692 0.779 0.075 0.382 0.09 0 0 1 0 -1 0 -1 0 1 0;0.294 0.118 0.06 0.068 -.009 -.068 -.264 0.243 -.191 1.485 1.683 0.768 0.057 0.38 0.087 0 0 1 0 -1 0 -1 0 1 0;0.296 0.128 0.042 0.044 -.011 -.068 -.258 0.219 -.206 1.479 1.672 0.734 0.044 0.365 0.084 0 0 1 0 -1 0 -1 0 1 0;0.296 0.136 0.027 0.021 -.015 -.067 -.248 0.192 -.225 1.472 1.66 0.688 0.037 0.343 0.081 0 0 1 0 -1 1 1 0 1 0;0.294 0.139 0.021 -.002 -.016 -.066 -.232 0.176 -.238 1.464 1.647 0.675 0.038 0.335 0.078 0 0 1 0 -1 1 1 0 1 0;0.292 0.139 0.024 -.024 -.016 -.066 -.211 0.172 -.247 1.455 1.632 0.69 0.047 0.342 0.076 0 0 1 0 1 0 -1 0 1 0;0.288 0.138 0.02 -.046 -.016 -.066 -.192 0.161 -.259 1.445 1.616 0.683 0.053 0.338 0.073 0 0 1 0 1 1 -1 0 1 0;0.284 0.135 0.008 -.069 -.019 -.065 -.175 0.141 -.273 1.434 1.598 0.647 0.057 0.318 0.07 0 0 1 0 1 1 1 0 1 0;0.279 0.129 -.006 -.094 -.02 -.062 -.161 0.127 -.282 1.421 1.579 0.621 0.059 0.305 0.067 0 0 1 0 0 0 -1 0 0 0;0.273 0.121 -.021 -.097 -.021 -.059 -.165 0.111 -.289 1.407 1.558 0.589 0.059 0.289 0.067 0 0 1 0 0 0 1 0 0 0;0.267 0.114 -.033 -.099 -.02 -.057 -.169 0.099 -.295 1.392 1.536 0.57 0.059 0.279 0.067 0 0 1 0 0 0 -1 0 0 0;0.268 0.11 -.053 0.02 0.024 -.113 -.181 0.079 -.297 1.375 1.516 0.534 0.056 0.261 0.067 0 0 1 0 -1 0 1 0 1 0;0.269 0.106 -.069 -.005 0.022 -.113 -.169 0.067 -.302 1.357 1.493 0.513 0.056 0.251 0.065 0 0 1 0 -1 0 -1 0 1 0;0.269 0.101 -.082 -.028 0.019 -.113 -.154 0.051 -.309 1.337 1.47 0.488 0.061 0.236 0.062 0 0 1 0 -1 1 -1 0 1 0;0.269 0.091 -.094 -.05 0.012 -.114 -.134 0.025 -.318 1.318 1.445 0.436 0.074 0.206 0.059 0 0 1 0 -1 0 1 0 1 0;0.268 0.08 -.1 -.07 0.009 -.116 -.11 0.004 -.326 1.297 1.419 0.405 0.092 0.183 0.056 0 0 1 0 -1 0 -1 0 1 0;0.267 0.07 -.103 -.088 0.005 -.119 -.082 -.02 -.334 1.275 1.391 0.373 0.116 0.158 0.053 0 0 1 0 -1 0 1 0 1 0;0.266 0.061 -.1 -.105 0.003 -.124 -.05 -.038 -.341 1.253 1.362 0.361 0.145 0.141 0.051 0 0 1 0 -1 -1 1 0 1 0;0.264 0.059 -.092 -.119 0.007 -.131 -.013 -.042 -.347 1.23 1.331 0.392 0.179 0.144 0.048 0 0 1 0 -1 -1 1 0 1 0;0.261 0.063 -.079 -.132 0.015 -.14 0.031 -.033 -.353 1.205 1.299 0.457 0.216 0.166 0.045 0 0 1 0 -1 -1 1 0 1 0;0.262 0.07 -.069 0.074 0.047 -.282 0.064 -.018 -.348 1.181 1.265 0.533 0.25 0.193 0.042 0 0 1 0 -1 -1 -1 0 1 0;0.284 0.079 -.072 0.244 0.092 -.352 0.109 -.015 -.347 1.155 1.23 0.574 0.281 0.206 0.04 0 0 1 0 -1 -1 -1 0 1 0;0.31 0.09 -.073 0.252 0.091 -.328 0.159 -.026 -.34 1.128 1.194 0.575 0.313 0.205 0.037 0 0 1 0 -1 -1 1 0 1 0;0.337 0.104 -.063 0.261 0.097 -.299 0.214 -.031 -.325 1.1 1.156 0.58 0.343 0.213 0.034 0 0 1 0 -1 -1 -1 0 1 0;0.362 0.123 -.044 0.269 0.102 -.267 0.272 -.035 -.3 1.07 1.117 0.566 0.37 0.221 0.031 0 0 1 0 -1 -1 -1 0 1 0;0.383 0.147 -.016 0.275 0.109 -.231 0.332 -.036 -.263 1.039 1.076 0.529 0.393 0.233 0.028 0 0 1 0 -1 -1 1 0 1 0;0.396 0.177 0.03 0.276 0.128 -.186 0.391 -.02 -.214 1.006 1.034 0.508 0.406 0.258 0.026 0 0 1 0 -1 -1 1 0 1 0;0.398 0.208 0.093 0.269 0.153 -.133 0.443 0.007 -.153 0.97 0.991 0.492 0.405 0.287 0.023 0 0 1 0 1 1 1 0 1 0;0.39 0.229 0.163 0.253 0.176 -.079 0.483 0.033 -.087 0.933 0.946 0.481 0.393 0.308 0.02 0 0 1 0 1 1 1 0 1 0;0.374 0.235 0.237 0.228 0.191 -.026 0.513 0.052 -.02 0.892 0.9 0.474 0.37 0.314 0.017 0 0 1 0 1 1 1 0 1 0;0.353 0.224 0.312 0.198 0.196 0.026 0.535 0.059 0.045 0.848 0.852 0.468 0.342 0.302 0.015 0 0 1 0 1 1 1 0 1 0;0.329 0.192 0.383 0.165 0.191 0.074 0.552 0.052 0.104 0.801 0.803 0.464 0.313 0.271 0.012 0 0 1 0 1 1 1 0 1 0;0.306 0.141 0.445 0.143 0.176 0.117 0.559 0.031 0.152 0.751 0.753 0.46 0.285 0.221 0.01 0 0 1 0 1 1 1 0 0 0;0.287 0.072 0.495 0.132 0.152 0.154 0.558 -.004 0.186 0.7 0.701 0.456 0.261 0.156 0.01 0 0 1 0 1 1 1 1 0 0;0.272 -.007 0.528 0.123 0.121 0.184 0.559 -.046 0.205 0.647 0.648 0.453 0.242 0.083 0.01 0 0 1 0 1 -1 0 1 0 0;0.264 -.078 0.548 0.114 0.093 0.203 0.562 -.078 0.21 0.592 0.594 0.446 0.227 0.019 0.01 0 0 1 0 1 -1 0 1 0 0;0.262 -.137 0.557 0.106 0.068 0.215 0.569 -.1 0.206 0.536 0.538 0.44 0.218 -.034 0.01 0 0 1 0 1 -1 0 1 0 0;0.27 -.186 0.56 0.101 0.047 0.221 0.581 -.11 0.194 0.478 0.48 0.437 0.216 -.076 0.01 0 0 1 0 1 -1 0 1 0 0;0.289 -.221 0.56 0.099 0.032 0.223 0.596 -.107 0.176 0.419 0.422 0.44 0.222 -.105 0.01 0 0 1 0 1 -1 -1 0 0 0;0.317 -.224 0.565 0.1 0.029 0.222 0.614 -.088 0.156 0.358 0.362 0.456 0.235 -.109 0.01 0 0 1 0 1 -1 -1 0 0 0;0.356 -.199 0.574 0.104 0.036 0.217 0.633 -.054 0.13 0.296 0.3 0.488 0.255 -.092 0.01 0 0 1 0 1 -.772 -.685 0 0 0;0.403 -.154 0.579 0.109 0.05 0.21 0.651 -.012 0.094 0.232 0.237 0.534 0.279 -.062 0.01 0 0 1 0 1 -.213 -.331 0 0 0;0.455 -.101 0.575 0.117 0.065 0.2 0.665 0.029 0.047 0.166 0.173 0.593 0.306 -.028 0.01 0 0 1 0 1 0.339 -.189 0 0 0;0.483 -.037 0.568 -.489 -.03 0.606 0.485 0.002 0.041 0.113 0.219 0.729 0.364 0.019 0.01 0 0 1 0 -1 -1 1 0 0 0;0.558 0.008 0.518 -.25 0.072 0.556 0.403 -.026 0.037 0.083 0.256 0.848 0.423 0.04 0.01 0 0 1 0 -1 -1 1 0 0 0;0.644 0.003 0.437 -.109 0.049 0.536 0.391 -.018 -.013 0.061 0.291 0.94 0.469 0.036 0.01 0 0 1 0 -1 -1 1 0 0 0;0.716 0.005 0.348 -.014 0.051 0.492 0.39 -.022 -.058 0.044 0.325 0.988 0.493 0.037 0.008 0 1 1 0 -1 0 -1 0 1 0;0.752 0.011 0.299 0.006 0.036 0.396 0.408 -.01 -.042 0.033 0.357 0.999 0.498 0.04 0.006 0.25 1 1 0 -1 0 -1 0 1 0;0.76 0.014 0.305 -.021 0.029 0.301 0.435 -.004 0.005 0.031 0.388 1 0.498 0.041 0.003 0.25 1 1 0 -1 0 -1 0 1 0;0.756 0.017 0.33 -.059 0.026 0.277 0.463 -.002 0.013 0.032 0.417 1 0.498 0.042 0 0.25 1 1 0 -1 0 -1 0 1 0;0.75 0.019 0.354 -.074 0.025 0.264 0.474 -.001 0.013 0.033 0.445 1 0.498 0.043 0 0.25 1 1 -1 1 -1 1 0 1 0;0.742 0.04 0.376 -.084 0.052 0.253 0.48 -.012 0.011 0.033 0.472 1 0.497 0.055 0 0.25 1 1 -1 1 -1 1 0 1 0;0.731 0.082 0.397 -.098 0.074 0.24 0.488 -.008 0.01 0.034 0.497 1 0.493 0.081 0 0.25 1 1 -1 1 -1 1 0 1 0;0.715 0.134 0.417 -.113 0.099 0.226 0.496 -.001 0.009 0.034 0.52 1 0.487 0.113 0 0.25 1 1 0 -1 0 1 0 1 0;0.698 0.174 0.435 -.131 0.099 0.212 0.505 0.017 0.009 0.034 0.542 1 0.481 0.137 0 0.25 1 1 0 -1 0 1 0 1 0;0.682 0.2 0.452 -.146 0.111 0.198 0.514 0.018 0.009 0.034 0.563 1 0.477 0.151 0 0.25 1 1 0 -1 0 1 0 1 0;0.666 0.219 0.468 -.16 0.123 0.183 0.523 0.014 0.009 0.034 0.582 1 0.473 0.161 0 0.25 1 1 0 0 0 -1 0 1 0;0.65 0.235 0.482 -.173 0.133 0.168 0.531 0.01 0.009 0.034 0.6 1 0.471 0.168 0 0.25 1 1 0 0 0 -1 0 1 0;0.634 0.25 0.495 -.185 0.14 0.153 0.539 0.007 0.009 0.034 0.616 1 0.469 0.174 0 0.25 1 1 0 0 0 -1 0 1 0;0.617 0.263 0.507 -.196 0.144 0.139 0.548 0.004 0.009 0.034 0.631 1 0.467 0.179 0 0.25 1 1 0 0 0 -1 0 1 0;0.6 0.276 0.518 -.207 0.147 0.124 0.555 0.003 0.009 0.034 0.644 1 0.465 0.184 0 0.25 1 1 0 0 0 -1 0 1 0;0.582 0.289 0.528 -.218 0.149 0.109 0.563 0.002 0.009 0.034 0.656 1 0.463 0.189 0 0.25 1 1 0 0 0 -1 0 1 0;0.563 0.302 0.536 -.228 0.15 0.094 0.57 0.001 0.01 0.034 0.666 1 0.46 0.195 0 0.25 1 1 0 0 0 -1 0 1 0;0.543 0.315 0.543 -.238 0.15 0.08 0.577 0.001 0.01 0.034 0.675 1 0.458 0.2 0 0.25 1 1 0 0 0 -1 0 1 0;0.523 0.327 0.549 -.247 0.151 0.065 0.584 0 0.01 0.034 0.682 1 0.456 0.206 0 0.25 1 1 0 0 0 -1 0 1 0;0.502 0.34 0.554 -.256 0.151 0.05 0.59 0 0.01 0.034 0.688 1 0.453 0.212 0 0.25 1 1 1 0 1 1 0 1 0;0.488 0.34 0.557 -.257 0.127 0.036 0.594 0.009 0.01 0.034 0.693 1 0.455 0.208 0 0.25 1 1 1 0 1 1 0 1 0;0.482 0.326 0.56 -.258 0.111 0.021 0.598 0.002 0.01 0.034 0.696 1 0.461 0.193 0 0.25 1 1 1 0 1 1 0 1 0;0.48 0.305 0.561 -.257 0.091 0.007 0.602 -.007 0.01 0.034 0.698 1 0.47 0.171 0 0.25 1 1 0 0 0 0 1 1 0
0.288 0.11 0.076 0.093 -.01 -.065 -.266 0.259 -.189 1.489 1.692 0.779 0.075 0.382 0.09 0 0 1 0 -1 0 -1 0 1 0;0.294 0.118 0.06 0.068 -.009 -.068 -.264 0.243 -.191 1.485 1.683 0.768 0.057 0.38 0.087 0 0 1 0 -1 0 -1 0 1 0;0.296 0.128 0.042 0.044 -.011 -.068 -.258 0.219 -.206 1.479 1.672 0.734 0.044 0.365 0.084 0 0 1 0 -1 0 -1 0 1 0;0.296 0.136 0.027 0.021 -.015 -.067 -.248 0.192 -.225 1.472 1.66 0.688 0.037 0.343 0.081 0 0 1 0 -1 1 1 0 1 0;0.294 0.139 0.021 -.002 -.016 -.066 -.232 0.176 -.238 1.464 1.647 0.675 0.038 0.335 0.078 0 0 1 0 -1 1 1 0 1 0;0.292 0.139 0.024 -.024 -.016 -.066 -.211 0.172 -.247 1.455 1.632 0.69 0.047 0.342 0.076 0 0 1 0 1 0 -1 0 1 0;0.288 0.138 0.02 -.046 -.016 -.066 -.192 0.161 -.259 1.445 1.616 0.683 0.053 0.338 0.073 0 0 1 0 1 1 -1 0 1 0;0.284 0.135 0.008 -.069 -.019 -.065 -.175 0.141 -.273 1.434 1.598 0.647 0.057 0.318 0.07 0 0 1 0 1 1 1 0 1 0;0.279 0.129 -.006 -.094 -.02 -.062 -.161 0.127 -.282 1.421 1.579 0.621 0.059 0.305 0.067 0 0 1 0 0 0 -1 0 0 0;0.273 0.121 -.021 -.097 -.021 -.059 -.165 0.111 -.289 1.407 1.558 0.589 0.059 0.289 0.067 0 0 1 0 0 0 1 0 0 0;0.267 0.114 -.033 -.099 -.02 -.057 -.169 0.099 -.295 1.392 1.536 0.57 0.059 0.279 0.067 0 0 1 0 0 0 -1 0 0 0;0.268 0.11 -.053 0.02 0.024 -.113 -.181 0.079 -.297 1.375 1.516 0.534 0.056 0.261 0.067 0 0 1 0 -1 0 1 0 1 0;0.269 0.106 -.069 -.005 0.022 -.113 -.169 0.067 -.302 1.357 1.493 0.513 0.056 0.251 0.065 0 0 1 0 -1 0 -1 0 1 0;0.269 0.101 -.082 -.028 0.019 -.113 -.154 0.051 -.309 1.337 1.47 0.488 0.061 0.236 0.062 0 0 1 0 -1 1 -1 0 1 0;0.269 0.091 -.094 -.05 0.012 -.114 -.134 0.025 -.318 1.318 1.445 0.436 0.074 0.206 0.059 0 0 1 0 -1 0 1 0 1 0;0.268 0.08 -.1 -.07 0.009 -.116 -.11 0.004 -.326 1.297 1.419 0.405 0.092 0.183 0.056 0 0 1 0 -1 0 -1 0 1 0;0.267 0.07 -.103 -.088 0.005 -.119 -.082 -.02 -.334 1.275 1.391 0.373 0.116 0.158 0.053 0 0 1 0 -1 0 1 0 1 0;0.266 0.061 -.1 -.105 0.003 -.124 -.05 -.038 -.341 1.253 1.362 0.361 0.145 0.141 0.051 0 0 1 0 -1 -1 1 0 1 0;0.264 0.059 -.092 -.119 0.007 -.131 -.013 -.042 -.347 1.23 1.331 0.392 0.179 0.144 0.048 0 0 1 0 -1 -1 1 0 1 0;0.261 0.063 -.079 -.132 0.015 -.14 0.031 -.033 -.353 1.205 1.299 0.457 0.216 0.166 0.045 0 0 1 0 -1 -1 1 0 1 0;0.262 0.07 -.069 0.074 0.047 -.282 0.064 -.018 -.348 1.181 1.265 0.533 0.25 0.193 0.042 0 0 1 0 -1 -1 -1 0 1 0;0.284 0.079 -.072 0.244 0.092 -.352 0.109 -.015 -.347 1.155 1.23 0.574 0.281 0.206 0.04 0 0 1 0 -1 -1 -1 0 1 0;0.31 0.09 -.073 0.252 0.091 -.328 0.159 -.026 -.34 1.128 1.194 0.575 0.313 0.205 0.037 0 0 1 0 -1 -1 1 0 1 0;0.337 0.104 -.063 0.261 0.097 -.299 0.214 -.031 -.325 1.1 1.156 0.58 0.343 0.213 0.034 0 0 1 0 -1 -1 -1 0 1 0;0.362 0.123 -.044 0.269 0.102 -.267 0.272 -.035 -.3 1.07 1.117 0.566 0.37 0.221 0.031 0 0 1 0 -1 -1 -1 0 1 0;0.383 0.147 -.016 0.275 0.109 -.231 0.332 -.036 -.263 1.039 1.076 0.529 0.393 0.233 0.028 0 0 1 0 -1 -1 1 0 1 0;0.396 0.177 0.03 0.276 0.128 -.186 0.391 -.02 -.214 1.006 1.034 0.508 0.406 0.258 0.026 0 0 1 0 -1 -1 1 0 1 0;0.398 0.208 0.093 0.269 0.153 -.133 0.443 0.007 -.153 0.97 0.991 0.492 0.405 0.287 0.023 0 0 1 0 1 1 1 0 1 0;0.39 0.229 0.163 0.253 0.176 -.079 0.483 0.033 -.087 0.933 0.946 0.481 0.393 0.308 0.02 0 0 1 0 1 1 1 0 1 0;0.374 0.235 0.237 0.228 0.191 -.026 0.513 0.052 -.02 0.892 0.9 0.474 0.37 0.314 0.017 0 0 1 0 1 1 1 0 1 0;0.353 0.224 0.312 0.198 0.196 0.026 0.535 0.059 0.045 0.848 0.852 0.468 0.342 0.302 0.015 0 0 1 0 1 1 1 0 1 0;0.329 0.192 0.383 0.165 0.191 0.074 0.552 0.052 0.104 0.801 0.803 0.464 0.313 0.271 0.012 0 0 1 0 1 1 1 0 1 0;0.306 0.141 0.445 0.143 0.176 0.117 0.559 0.031 0.152 0.751 0.753 0.46 0.285 0.221 0.01 0 0 1 0 1 1 1 0 0 0;0.287 0.072 0.495 0.132 0.152 0.154 0.558 -.004 0.186 0.7 0.701 0.456 0.261 0.156 0.01 0 0 1 0 1 1 1 1 0 0;0.272 -.007 0.528 0.123 0.121 0.184 0.559 -.046 0.205 0.647 0.648 0.453 0.242 0.083 0.01 0 0 1 0 1 -1 0 1 0 0;0.264 -.078 0.548 0.114 0.093 0.203 0.562 -.078 0.21 0.592 0.594 0.446 0.227 0.019 0.01 0 0 1 0 1 -1 0 1 0 0;0.262 -.137 0.557 0.106 0.068 0.215 0.569 -.1 0.206 0.536 0.538 0.44 0.218 -.034 0.01 0 0 1 0 1 -1 0 1 0 0;0.27 -.186 0.56 0.101 0.047 0.221 0.581 -.11 0.194 0.478 0.48 0.437 0.216 -.076 0.01 0 0 1 0 1 -1 0 1 0 0;0.289 -.221 0.56 0.099 0.032 0.223 0.596 -.107 0.176 0.419 0.422 0.44 0.222 -.105 0.01 0 0 1 0 1 -1 -1 0 0 0;0.317 -.224 0.565 0.1 0.029 0.222 0.614 -.088 0.156 0.358 0.362 0.456 0.235 -.109 0.01 0 0 1 0 1 -1 -1 0 0 0;0.356 -.199 0.574 0.104 0.036 0.217 0.633 -.054 0.13 0.296 0.3 0.488 0.255 -.092 0.01 0 0 1 0 1 -.772 -.685 0 0 0;0.403 -.154 0.579 0.109 0.05 0.21 0.651 -.012 0.094 0.232 0.237 0.534 0.279 -.062 0.01 0 0 1 0 1 -.213 -.331 0 0 0;0.455 -.101 0.575 0.117 0.065 0.2 0.665 0.029 0.047 0.166 0.173 0.593 0.306 -.028 0.01 0 0 1 0 1 0.339 -.189 0 0 0;0.483 -.037 0.568 -.489 -.03 0.606 0.485 0.002 0.041 0.113 0.219 0.729 0.364 0.019 0.01 0 0 1 0 -1 -1 1 0 0 0;0.558 0.008 0.518 -.25 0.072 0.556 0.403 -.026 0.037 0.083 0.256 0.848 0.423 0.04 0.01 0 0 1 0 -1 -1 1 0 0 0;0.644 0.003 0.437 -.109 0.049 0.536 0.391 -.018 -.013 0.061 0.291 0.94 0.469 0.036 0.01 0 0 1 0 -1 -1 1 0 0 0;0.716 0.005 0.348 -.014 0.051 0.492 0.39 -.022 -.058 0.044 0.325 0.988 0.493 0.037 0.008 0 1 1 0 -1 0 -1 0 1 0;0.752 0.011 0.299 0.006 0.036 0.396 0.408 -.01 -.042 0.033 0.357 0.999 0.498 0.04 0.006 0.25 1 1 0 -1 0 -1 0 1 0;0.76 0.014 0.305 -.021 0.029 0.301 0.435 -.004 0.005 0.031 0.388 1 0.498 0.041 0.003 0.25 1 1 0 -1 0 -1 0 1 0;0.756 0.017 0.33 -.059 0.026 0.277 0.463 -.002 0.013 0.032 0.417 1 0.498 0.042 0 0.25 1 1 0 -1 0 -1 0 1 0;0.75 0.019 0.354 -.074 0.025 0.264 0.474 -.001 0.013 0.033 0.445 1 0.498 0.043 0 0.25 1 1 -1 1 -1 1 0 1 0;0.742 0.04 0.376 -.084 0.052 0.253 0.48 -.012 0.011 0.033 0.472 1 0.497 0.055 0 0.25 1 1 -1 1 -1 1 0 1 0;0.731 0.082 0.397 -.098 0.074 0.24 0.488 -.008 0.01 0.034 0.497 1 0.493 0.081 0 0.25 1 1 -1 1 -1 1 0 1 0;0.715 0.134 0.417 -.113 0.099 0.226 0.496 -.001 0.009 0.034 0.52 1 0.487 0.113 0 0.25 1 1 0 -1 0 1 0 1 0;0.698 0.174 0.435 -.131 0.099 0.212 0.505 0.017 0.009 0.034 0.542 1 0.481 0.137 0 0.25 1 1 0 -1 0 1 0 1 0;0.682 0.2 0.452 -.146 0.111 0.198 0.514 0.018 0.009 0.034 0.563 1 0.477 0.151 0 0.25 1 1 0 -1 0 1 0 1 0;0.666 0.219 0.468 -.16 0.123 0.183 0.523 0.014 0.009 0.034 0.582 1 0.473 0.161 0 0.25 1 1 0 0 0 -1 0 1 0;0.65 0.235 0.482 -.173 0.133 0.168 0.531 0.01 0.009 0.034 0.6 1 0.471 0.168 0 0.25 1 1 0 0 0 -1 0 1 0;0.634 0.25 0.495 -.185 0.14 0.153 0.539 0.007 0.009 0.034 0.616 1 0.469 0.174 0 0.25 1 1 0 0 0 -1 0 1 0;0.617 0.263 0.507 -.196 0.144 0.139 0.548 0.004 0.009 0.034 0.631 1 0.467 0.179 0 0.25 1 1 0 0 0 -1 0 1 0;0.6 0.276 0.518 -.207 0.147 0.124 0.555 0.003 0.009 0.034 0.644 1 0.465 0.184 0 0.25 1 1 0 0 0 -1 0 1 0;0.582 0.289 0.528 -.218 0.149 0.109 0.563 0.002 0.009 0.034 0.656 1 0.463 0.189 0 0.25 1 1 0 0 0 -1 0 1 0;0.563 0.302 0.536 -.228 0.15 0.094 0.57 0.001 0.01 0.034 0.666 1 0.46 0.195 0 0.25 1 1 0 0 0 -1 0 1 0;0.543 0.315 0.543 -.238 0.15 0.08 0.577 0.001 0.01 0.034 0.675 1 0.458 0.2 0 0.25 1 1 0 0 0 -1 0 1 0;0.523 0.327 0.549 -.247 0.151 0.065 0.584 0 0.01 0.034 0.682 1 0.456 0.206 0 0.25 1 1 0 0 0 -1 0 1 0;0.502 0.34 0.554 -.256 0.151 0.05 0.59 0 0.01 0.034 0.688 1 0.453 0.212 0 0.25 1 1 1 0 1 1 0 1 0;0.488 0.34 0.557 -.257 0.127 0.036 0.594 0.009 0.01 0.034 0.693 1 0.455 0.208 0 0.25 1 1 1 0 1 1 0 1 0;0.482 0.326 0.56 -.258 0.111 0.021 0.598 0.002 0.01 0.034 0.696 1 0.461 0.193 0 0.25 1 1 1 0 1 1 0 1 0;0.48 0.305 0.561 -.257 0.091 0.007 0.602 -.007 0.01 0.034 0.698 1 0.47 0.171 0 0.25 1 1 0 0 0 0 1 1 0;0.471 0.291 0.544 -.262 0.091 -.213 0.608 -.026 0.164 0.054 0.698 1 0.475 0.156 0 0.25 1 1 0 0 0 0 1 1 0;0.458 0.283 0.526 -.264 0.091 -.24 0.61 -.038 0.173 0.076 0.697 1 0.477 0.148 0 0.25 0 1 0 0 0 0 1 1 0;0.444 0.278 0.504 -.263 0.099 -.272 0.61 -.056 0.187 0.098 0.694 1 0.479 0.142 0 0.25 0 1 0 0 0 0 1 1 0;0.432 0.271 0.48 -.264 0.108 -.302 0.611 -.073 0.197 0.123 0.69 1 0.481 0.137 0 0.25 0 1 0 1 0 0 1 1 1;0.425 0.262 0.45 -.27 0.12 -.328 0.614 -.092 0.197 0.15 0.684 1 0.482 0.134 0 0.25 0 1 0 1 0 1 1 1 1;0.422 0.241 0.421 -.28 0.144 -.328 0.619 -.114 0.173 0.177 0.677 0.996 0.482 0.133 0 0.25 0 1 -1 1 -1 1 0 1 0;0.419 0.217 0.394 -.294 0.172 -.302 0.624 -.133 0.124 0.204 0.669 0.984 0.48 0.138 0 0.25 0 1 0 0 0 -1 0 1 0;0.413 0.211 0.361 -.308 0.188 -.28 0.627 -.141 0.079 0.229 0.659 0.971 0.478 0.145 0 0.25 0 1 0 0 0 0 0 1 0;0.394 0.2 0.334 -.549 -.145 -.316 0.803 0.114 0.084 0.252 0.648 0.957 0.475 0.151 0 0 0 1 0 -1 0 1 1 1 1;0.317 0.119 0.37 -.518 -.073 -.388 0.791 0.088 0.17 0.274 0.635 0.9 0.475 0.152 0 0 0 0 0 1 0 0 1 0 1;0.249 0.037 0.372 -.49 0.016 -.429 0.777 0.048 0.23 0.295 0.621 0.791 0.468 0.138 0 0 0 0 -1 1 -1 0 0 0 0;0.199 -.038 0.342 -.479 0.111 -.428 0.77 0.006 0.25 0.314 0.605 0.634 0.462 0.115 0 0 0 0 1 1 1 1 0 0 0;0.156 -.1 0.293 -.475 0.209 -.395 0.768 -.045 0.247 0.332 0.588 0.434 0.457 0.078 0 0 0 0 1 1 1 1 0 0 0;0.101 -.145 0.242 -.459 0.18 -.339 0.757 -.008 0.253 0.342 0.57 0.219 0.441 0.032 0 0 0 1 0 0 0 0 0 0 0;0.034 -.172 0.191 -.414 0.222 -.357 0.718 -.037 0.347 0.343 0.55 0.018 0.399 -.019 0 0 0 0 0 0 0 -1 1 0 1;-.017 -.189 0.159 -.218 -.143 0.343 0.638 -.06 0.408 0.341 0.54 -.134 0.335 -.063 0 0 0 1 1 0 1 0 0 0 0;-.063 -.226 0.145 -.274 -.166 0.279 0.558 -.138 0.498 0.339 0.547 -.293 0.249 -.125 0 0 0 1 0 0 0 -1 1 1 1;-.111 -.261 0.111 -.319 -.188 0.203 0.465 -.223 0.56 0.338 0.552 -.432 0.149 -.197 0 0 0 1 0 0 0 -1 1 1 1;-.154 -.291 0.058 -.351 -.201 0.119 0.363 -.313 0.592 0.337 0.556 -.547 0.036 -.271 0 0 0 1 0 0 0 -1 1 1 1;-.188 -.312 -.014 -.369 -.201 0.03 0.258 -.406 0.591 0.336 0.559 -.631 -.087 -.34 0 0 0 0 0 -1 0 0 1 0 1;-.209 -.318 -.104 -.371 -.188 -.059 0.159 -.505 0.548 0.335 0.56 -.691 -.216 -.39 0 0 0 0 0 -1 0 0 1 0 1
0.28 0.348 0.466 0.069 0.381 0.315 0.574 0.024 0.007 0.146 0.773 0.755 0.444 -.114 0.183 0.25 1 1 -1 0 -1 0 0 0 0;0.278 0.388 0.49 0.047 0.421 0.291 0.578 0.026 0.001 0.134 0.808 0.782 0.459 -.088 0.183 0.25 1 1 -1 0 -1 0 0 0 0;0.26 0.407 0.525 -.191 -.046 0.468 0.582 0.028 -.002 0.121 0.837 0.807 0.47 -.06 0.183 0.25 1 1 -1 0 -1 0 0 0 0;0.235 0.401 0.568 -.166 -.04 0.426 0.577 0.038 0.003 0.107 0.862 0.836 0.479 -.031 0.183 0.25 1 0 -1 0 -1 -1 0 0 0;0.22 0.39 0.609 -.132 -.029 0.375 0.566 0.045 0.012 0.095 0.884 0.866 0.486 -.002 0.183 0.25 1 0 -1 0 -1 -1 0 0 0;0.21 0.382 0.642 -.1 -.006 0.35 0.554 0.049 0 0.083 0.906 0.891 0.49 0.03 0.183 0.25 1 0 -1 0 -1 -1 0 0 0;0.21 0.359 0.681 -.068 0.009 0.314 0.54 0.056 -.005 0.071 0.926 0.924 0.491 0.062 0.183 0.25 1 0 -1 0 -1 -1 0 0 0;0.215 0.337 0.715 -.04 0.041 0.271 0.526 0.053 -.004 0.061 0.944 0.95 0.488 0.095 0.183 0.25 1 0 -1 0 -1 -1 0 0 0;0.224 0.325 0.74 -.016 0.078 0.236 0.511 0.051 -.008 0.052 0.961 0.968 0.482 0.13 0.183 0.25 1 0 -1 0 -1 -1 0 0 0;0.248 0.292 0.766 0.008 0.071 0.208 0.496 0.068 -.017 0.045 0.977 0.986 0.476 0.152 0.183 0.25 1 0 1 1 1 1 0 0 0;0.271 0.267 0.786 0.026 0.075 0.171 0.487 0.057 -.008 0.04 0.991 0.993 0.477 0.151 0.183 0.25 1 0 1 1 1 1 0 0 0;0.297 0.226 0.805 0.045 0.065 0.15 0.478 0.04 -.008 0.037 1.003 0.997 0.481 0.135 0.183 0.25 1 0 1 1 1 1 0 0 0;0.316 0.194 0.82 0.061 0.07 0.122 0.47 0.013 0.001 0.035 1.015 0.999 0.486 0.117 0.183 0.25 1 0 0 0 0 0 0 0 0;0.329 0.178 0.831 0.074 0.07 0.099 0.462 0.001 0.006 0.034 1.024 1 0.488 0.108 0.183 0.25 1 0 0 0 0 0 0 0 0;0.341 0.171 0.839 0.086 0.065 0.08 0.453 -.002 0.007 0.033 1.033 1 0.489 0.104 0.183 0.25 1 0 0 -1 0 0 0 0 0;0.352 0.169 0.837 0.075 0.05 -.136 0.461 0.003 0.158 0.043 1.039 1 0.49 0.1 0.181 0.25 1 1 0.693 0 0 0 1 1 0;0.363 0.159 0.824 0.041 0.035 -.162 0.488 0 0.165 0.064 1.045 1 0.492 0.087 0.178 0.25 1 1 0 0 0 0 1 1 0;0.372 0.15 0.808 0.017 0.035 -.192 0.506 -.014 0.176 0.086 1.049 1 0.494 0.075 0.176 0.25 0 1 0 1 0 0 1 1 0;0.387 0.142 0.785 -.009 0.035 -.225 0.526 -.027 0.182 0.11 1.051 1 0.496 0.064 0.173 0.25 0 1 0 1 0 0 1 1 0;0.41 0.134 0.754 -.04 0.036 -.256 0.548 -.04 0.18 0.135 1.052 0.999 0.497 0.054 0.17 0.25 0 1 0 1 0 0 1 1 0;0.438 0.126 0.713 -.075 0.038 -.286 0.571 -.052 0.17 0.163 1.052 0.997 0.497 0.044 0.167 0.25 0 1 0 1 0 0 1 1 0;0.471 0.119 0.663 -.115 0.041 -.296 0.595 -.065 0.138 0.191 1.05 0.992 0.495 0.035 0.165 0.25 0 1 0 0 0 0 0 1 0;0.499 0.112 0.611 -.155 0.044 -.288 0.617 -.076 0.092 0.219 1.047 0.983 0.491 0.027 0.162 0.25 0 1 0 0 0 0 1 1 0;0.516 0.106 0.545 -.203 0.048 -.473 0.642 -.088 0.195 0.265 1.042 0.972 0.486 0.02 0.159 0 0 1 0 0 0 -1 0 1 0;0.523 0.113 0.479 -.249 0.04 -.463 0.663 -.094 0.155 0.31 1.036 0.96 0.48 0.01 0.156 0 0 1 0 -1 0 -1 0 1 0;0.518 0.135 0.414 -.289 0.017 -.454 0.681 -.097 0.126 0.354 1.028 0.948 0.475 -.005 0.153 0 0 1 0 -1 0 -1 0 0 0;0.505 0.162 0.35 -.302 -.02 -.447 0.68 -.097 0.109 0.397 1.019 0.933 0.471 -.026 0.153 0 0 1 0 -1 0 -1 0 0 0;0.485 0.189 0.288 -.309 -.068 -.439 0.677 -.096 0.104 0.439 1.008 0.908 0.469 -.05 0.153 0 0 1 0 -1 0 -1 0 0 0;0.46 0.211 0.226 -.327 -.125 -.426 0.685 -.093 0.111 0.48 0.996 0.869 0.468 -.078 0.151 0 0 1 0 -1 0 -1 0 1 0;0.432 0.22 0.167 -.347 -.18 -.409 0.696 -.091 0.126 0.52 0.983 0.815 0.469 -.104 0.149 0 0 1 0 0 1 1 0 1 0;0.404 0.207 0.121 -.369 -.206 -.398 0.706 -.101 0.137 0.559 0.968 0.778 0.469 -.124 0.146 0 0 1 0 -1 0 1 0 1 0;0.374 0.184 0.091 -.387 -.212 -.4 0.713 -.118 0.152 0.598 0.952 0.766 0.469 -.138 0.143 0 0 1 0 -1 0 -1 0 1 0;0.342 0.162 0.063 -.399 -.225 -.404 0.718 -.131 0.179 0.636 0.934 0.748 0.47 -.152 0.14 0 0 1 0 -1 -1 1 0 1 0;0.307 0.14 0.042 -.404 -.229 -.421 0.72 -.142 0.214 0.673 0.915 0.75 0.472 -.158 0.137 0 0 1 0 -1 -1 -1 0 1 0;0.272 0.121 0.02 -.4 -.245 -.438 0.718 -.141 0.26 0.709 0.895 0.742 0.474 -.159 0.135 0 0 1 0 1 -1 1 0 1 0;0.281 0.129 0.008 0.383 0.171 -.427 0.671 -.169 0.291 0.741 0.901 0.762 0.476 -.151 0.132 0 0 1 0 -1 -1 1 1 1 0;0.308 0.152 0.008 0.39 0.202 -.383 0.663 -.172 0.335 0.77 0.915 0.803 0.478 -.137 0.129 0 0 1 0 -1 -1 0 1 1 0;0.333 0.182 0.02 0.395 0.235 -.331 0.649 -.172 0.387 0.799 0.927 0.834 0.475 -.121 0.126 0 0 1 0 -1 0 1 1 1 0;0.315 0.18 0.064 -.217 -.247 -.058 0.626 -.185 0.439 0.825 0.939 0.863 0.467 -.11 0.124 0 0 1 0 1 0 1 0 1 0;0.281 0.161 0.107 -.224 -.246 -.109 0.603 -.215 0.476 0.85 0.951 0.886 0.454 -.108 0.121 0 0 1 0 1 0 0 0 1 0;0.245 0.138 0.136 -.227 -.24 -.154 0.586 -.247 0.5 0.873 0.961 0.889 0.44 -.109 0.118 0 0 1 0 1 0 1 0 1 0;0.223 0.128 0.158 0.161 0.134 0.036 0.556 -.296 0.501 0.894 0.973 0.88 0.428 -.107 0.115 0 0 1 0 1 1 0 0 1 0;0.217 0.139 0.185 0.127 0.138 0.053 0.562 -.303 0.507 0.911 0.99 0.861 0.419 -.099 0.112 0 0 1 0 1 1 0 0 1 0;0.211 0.148 0.208 0.1 0.14 0.066 0.569 -.311 0.507 0.926 1.005 0.84 0.411 -.093 0.11 0 0 1 0 1 1 1 0 0 0;0.207 0.147 0.234 0.091 0.137 0.08 0.569 -.335 0.49 0.939 1.019 0.82 0.405 -.099 0.11 0 0 1 0 1 1 1 0 0 0;0.206 0.135 0.261 0.084 0.129 0.095 0.574 -.374 0.455 0.951 1.032 0.797 0.402 -.116 0.11 0 0 1 0 1 1 0 1 0 0;0.21 0.121 0.283 0.08 0.12 0.108 0.582 -.409 0.411 0.961 1.043 0.774 0.402 -.134 0.11 0 0 1 0 1 1 0 1 0 0;0.213 0.1 0.293 -.05 -.05 -.071 0.592 -.438 0.364 0.97 1.052 0.757 0.405 -.15 0.11 0 0 1 0 1 0 -1 0 0 0;0.215 0.085 0.286 -.054 -.046 -.072 0.606 -.448 0.327 0.977 1.058 0.758 0.41 -.154 0.11 0 0 1 0 1 0 -1 0 0 0;0.22 0.084 0.271 -.059 -.046 -.07 0.624 -.442 0.302 0.983 1.063 0.78 0.419 -.146 0.11 0 0 1 0 1 0 -1 0 0 0;0.228 0.091 0.251 -.064 -.048 -.065 0.644 -.427 0.282 0.987 1.066 0.819 0.43 -.13 0.11 0 0 1 0 1 1 0 0 0 0;0.238 0.097 0.227 -.071 -.05 -.059 0.663 -.417 0.253 0.99 1.068 0.86 0.443 -.116 0.11 0 0 1 0 0 0 -1 0 0 0;0.245 0.105 0.201 -.077 -.053 -.051 0.679 -.405 0.233 0.991 1.068 0.9 0.454 -.098 0.11 0 0 1 0 0 0 0 0 0 0;0.25 0.111 0.176 -.082 -.054 -.043 0.692 -.395 0.214 0.99 1.067 0.929 0.464 -.08 0.11 0 0 1 0 0 0 0 0 0 0;0.252 0.113 0.155 -.087 -.055 -.036 0.703 -.389 0.192 0.988 1.065 0.95 0.472 -.063 0.11 0 0 1 0 0 0 0 0 0 0;0.252 0.114 0.135 -.091 -.056 -.03 0.712 -.386 0.169 0.985 1.061 0.963 0.48 -.047 0.11 0 0 1 0 0 0 0 0 0 0;0.251 0.12 0.125 0.022 0.087 0.085 0.714 -.391 0.144 0.98 1.059 0.97 0.485 -.025 0.11 0 0 1 0 0 0 0 0 0 0;0.254 0.131 0.124 0.005 0.089 0.083 0.735 -.385 0.124 0.972 1.06 0.974 0.488 -.001 0.108 0 0 1 0 1 1 1 0 1 0;0.258 0.136 0.124 -.017 0.089 0.084 0.757 -.389 0.087 0.963 1.059 0.981 0.491 0.018 0.106 0 0 1 0 0 1 0 0 0 0;0.261 0.138 0.125 -.038 0.089 0.086 0.773 -.401 0.049 0.951 1.057 0.987 0.493 0.037 0.103 0 0 1 0 1 1 0 0 0 0;0.266 0.138 0.122 -.04 0.09 0.088 0.771 -.421 0.002 0.938 1.054 0.993 0.494 0.056 0.102 0 0 1 0 0 1 0 0 0 0;0.273 0.136 0.119 -.035 0.091 0.09 0.757 -.448 -.043 0.923 1.049 0.997 0.493 0.079 0.102 0 0 1 0 0 1 0 0 0 0;0.28 0.131 0.117 -.036 0.092 0.092 0.74 -.481 -.084 0.907 1.042 0.999 0.489 0.105 0.101 0 0 1 0 0 1 0 0 1 0;0.287 0.122 0.115 -.052 0.095 0.094 0.726 -.521 -.122 0.89 1.034 0.999 0.481 0.138 0.099 0 0 1 0 0 1 0 0 1 0;0.293 0.111 0.115 -.067 0.1 0.096 0.704 -.568 -.158 0.871 1.025 0.999 0.466 0.181 0.096 0 0 1 0 0 1 0 0 1 0;0.298 0.099 0.113 -.081 0.107 0.097 0.672 -.622 -.18 0.851 1.014 0.997 0.441 0.232 0.093 0 0 1 0 0 1 -1 0 1 0;0.301 0.089 0.109 -.093 0.121 0.094 0.628 -.687 -.175 0.829 1.002 0.992 0.404 0.289 0.09 0 0 1 0 0 1 -1 0 1 0;0.303 0.079 0.104 -.103 0.139 0.085 0.573 -.759 -.137 0.806 0.989 0.98 0.355 0.338 0.087 0 0 1 0 -1 1 -1 0 1 0;0.302 0.071 0.1 -.111 0.16 0.069 0.504 -.829 -.062 0.782 0.974 0.958 0.306 0.369 0.085 0 0 1 0 -1 1 -1 0 1 0;0.3 0.062 0.098 -.116 0.181 0.049 0.421 -.888 0.032 0.757 0.957 0.924 0.266 0.378 0.082 0 0 1 0 0 1 0 0 1 0;0.296 0.053 0.096 -.117 0.201 0.027 0.325 -.929 0.122 0.731 0.939 0.884 0.241 0.371 0.079 0 0 1 0 0 -1 -1 0 1 0;0.292 0.048 0.092 -.117 0.217 0.001 0.234 -.945 0.228 0.704 0.92 0.83 0.223 0.351 0.076 0 0 1 0 0 -1 0 0 1 0;0.286 0.047 0.087 -.117 0.23 -.023 0.15 -.941 0.32 0.676 0.899 0.777 0.211 0.326 0.074 0 0 1 0 0 -1 0 0 1 0;0.28 0.048 0.08 -.119 0.238 -.047 0.077 -.922 0.404 0.648 0.877 0.723 0.203 0.299 0.071 0 0 1 0 0 -1 -1 0 1 0;0.276 0.051 0.072 0.134 0.185 -.052 -.002 -.885 0.485 0.619 0.854 0.664 0.2 0.265 0.068 0 0 1 0 -1 1 1 0 1 0;0.29 0.037 0.071 0.131 0.17 -.057 -.094 -.868 0.51 0.589 0.837 0.649 0.21 0.247 0.065 0 0 1 0 -1 -1 -1 1 1 0;0.302 0.022 0.074 0.126 0.155 -.061 -.19 -.836 0.535 0.558 0.819 0.64 0.229 0.224 0.062 0 0 1 0 -1 -1 -1 1 1 0;0.31 0.011 0.081 0.12 0.139 -.068 -.282 -.777 0.58 0.528 0.799 0.622 0.251 0.187 0.06 0 0 1 0 -1 -1 -1 1 1 0;0.315 0.004 0.093 0.113 0.122 -.075 -.371 -.691 0.631 0.497 0.777 0.595 0.276 0.137 0.057 0 0 1 0 0 -1 0 1 1 0;0.317 -.001 0.106 0.103 0.107 -.082 -.448 -.598 0.667 0.466 0.755 0.568 0.299 0.087 0.054 0 0 1 0 0 -1 0 1 1 0;0.342 0.007 0.084 1.057 0.579 -1.499 -.512 -.513 0.684 0.435 0.732 0.547 0.317 0.044 0.051 0 0 1 0 1 -1 1 0 0 0;0.433 0.029 -.024 1.151 0.443 -1.474 -.575 -.455 0.678 0.403 0.715 0.543 0.329 0.017 0.051 0 0 1 0 1 -1 1 0 0 0;0.546 -.007 -.094 1.353 0.169 -1.263 -.714 -.278 0.535 0.371 0.696 0.617 0.358 -.007 0.051 0 0 1 0 1 -1 1 0 0 0;0.668 -.056 -.154 1.456 0.13 -1.145 -.787 -.246 0.445 0.338 0.675 0.708 0.38 -.009 0.051 0 0 1 0 1 -1 -.654 0 0 0;0.794 -.113 -.212 1.524 0.053 -1.057 -.838 -.192 0.376 0.303 0.653 0.763 0.395 -.022 0.051 0 0 1 0 1 -1 -.268 0 0 0;0.918 -.183 -.271 1.564 -.044 -.994 -.873 -.129 0.325 0.267 0.63 0.796 0.403 -.04 0.051 0 0 1 0 1 -1 -.315 0 0 0;1.057 -.107 -.344 1.461 -.205 -.961 -.785 0.027 0.292 0.238 0.605 0.807 0.409 0.002 0.051 0 0 1 0 1 1 0.976 0 0 0;1.185 0.053 -.423 1.47 0.071 -.962 -.788 -.093 0.276 0.21 0.579 0.827 0.406 0.078 0.051 0 0 1 0 1 -1 -1 0 0 0;1.285 0.242 -.503 1.429 0.29 -.957 -.767 -.185 0.26 0.18 0.552 0.831 0.392 0.144 0.051 0 0 1 0 1 -1 -1 0 0 0;1.366 0.418 -.581 1.363 0.436 -.947 -.739 -.228 0.244 0.15 0.523 0.826 0.374 0.197 0.051 0 0 1 0 1 -1 -1 0 0 0
0.287 0.052 0.023 0.08 -.065 -.085 -.031 -.447 0.774 2.685 2.921 0.474 0.144 -.334 0.024 0.25 0 1 0 -1 0 0 0 0 0;0.291 0.058 0.027 0.084 -.062 -.082 -.048 -.449 0.772 2.689 2.92 0.487 0.147 -.326 0.024 0.25 0 1 0 -1 -1 0 0 0 0;0.293 0.068 0.035 0.084 -.058 -.078 -.066 -.455 0.766 2.691 2.918 0.506 0.147 -.317 0.024 0.25 0 1 0 1 0 1 0 1 0;0.294 0.076 0.044 0.067 -.052 -.077 -.065 -.483 0.747 2.693 2.914 0.54 0.149 -.319 0.021 0.25 0 1 0 -1 0 -1 0 0 0;0.293 0.085 0.053 0.049 -.049 -.075 -.069 -.494 0.739 2.694 2.909 0.556 0.148 -.312 0.018 0.25 0 1 0 1 1 1 0 0 0;0.291 0.09 0.061 0.037 -.045 -.075 -.072 -.519 0.72 2.694 2.902 0.582 0.148 -.314 0.016 0.25 0 1 0 1 -1 -1 0 0 0;0.288 0.099 0.062 0.039 -.044 -.074 -.072 -.524 0.716 2.693 2.894 0.581 0.154 -.304 0.016 0.25 0 1 0 1 1 1 0 1 0;0.285 0.107 0.061 0.019 -.042 -.075 -.047 -.537 0.707 2.691 2.884 0.586 0.164 -.298 0.013 0.25 0 1 0 1 1 1 0 1 0;0.281 0.111 0.06 -.003 -.04 -.076 -.023 -.554 0.694 2.687 2.873 0.597 0.172 -.297 0.01 0.25 0 1 0 -1 1 -1 0 0 0;0.277 0.114 0.058 -.024 -.039 -.077 -.007 -.564 0.687 2.683 2.861 0.6 0.176 -.293 0.008 0.25 0 1 0 1 1 1 0 0 0;0.273 0.113 0.053 -.025 -.038 -.079 -.001 -.579 0.675 2.677 2.847 0.608 0.184 -.294 0.008 0.25 0 1 0 1 0 -1 0 0 0;0.273 0.113 0.042 0.063 -.036 -.06 0.008 -.569 0.681 2.669 2.832 0.586 0.194 -.282 0.008 0.25 0 1 0 1 0 -1 0 0 0;0.278 0.113 0.027 0.05 -.038 -.061 0.03 -.55 0.697 2.66 2.818 0.551 0.206 -.265 0.006 0.25 0 1 0 -1 0 1 0 1 0;0.281 0.111 0.02 0.026 -.037 -.062 0.053 -.555 0.694 2.65 2.801 0.547 0.213 -.262 0.003 0.25 0 1 0 -1 0 -1 0 0 0;0.282 0.107 0.019 0.002 -.031 -.068 0.066 -.593 0.664 2.639 2.784 0.581 0.216 -.277 0.001 0.25 0 1 0 1 -1 1 0 0 0;0.282 0.103 0.022 -.007 -.012 -.079 0.077 -.695 0.559 2.626 2.765 0.695 0.224 -.327 0 0.25 0 1 0 1 -1 1 0 0 0;0.28 0.107 0.017 -.009 -.006 -.08 0.101 -.735 0.503 2.612 2.745 0.739 0.241 -.34 0 0.25 0 1 0 1 -1 1 0 0 0;0.276 0.113 0.011 -.014 0.002 -.08 0.139 -.781 0.421 2.597 2.723 0.793 0.265 -.354 0 0.25 0 1 0 1 -1 0.409 0 0 0;0.27 0.124 0.002 -.019 0.01 -.079 0.189 -.815 0.331 2.58 2.7 0.84 0.294 -.36 0 0.25 0 1 0 1 -1 0.102 0 0 0;0.262 0.139 -.01 -.027 0.016 -.077 0.247 -.834 0.239 2.562 2.675 0.874 0.326 -.355 0 0.25 0 1 0 1 -1 0.031 0 0 0;0.252 0.157 -.025 0.018 0.045 -.09 0.306 -.836 0.147 2.542 2.649 0.893 0.358 -.34 0 0.25 0 1 0 0.843 -1 0.024 0 0 0;0.239 0.179 -.042 0.005 0.053 -.088 0.368 -.825 0.056 2.521 2.622 0.9 0.388 -.314 0 0.25 0 1 0 -.252 -1 0.063 0 0 0;0.221 0.204 -.057 -.008 0.059 -.085 0.429 -.799 -.031 2.498 2.594 0.899 0.415 -.278 0 0.25 0 1 0 -.787 -1 0.087 0 0 0;0.197 0.23 -.066 -.02 0.063 -.08 0.489 -.759 -.111 2.474 2.564 0.896 0.437 -.233 0 0.25 0 1 0 -1 -1 0.118 0 0 0;0.167 0.256 -.071 -.033 0.065 -.076 0.549 -.706 -.183 2.449 2.533 0.894 0.454 -.179 0 0.25 0 1 0 -1 -.449 0.134 0 0 0;0.134 0.28 -.07 -.044 0.065 -.071 0.606 -.641 -.246 2.422 2.5 0.894 0.466 -.119 0 0.25 0 1 0 -1 -.071 0.142 0 0 0;0.1 0.3 -.066 -.055 0.064 -.066 0.656 -.571 -.298 2.394 2.466 0.899 0.472 -.057 0 0.25 0 1 0 -.984 0.157 0.134 0 0 0;0.066 0.316 -.059 -.064 0.062 -.062 0.698 -.498 -.339 2.365 2.431 0.907 0.472 0.003 0 0.25 0 1 0 -.756 0.331 0.118 0 0 0;0.033 0.327 -.051 -.071 0.06 -.059 0.735 -.425 -.368 2.334 2.394 0.919 0.468 0.06 0 0.25 0 1 0 -.756 0.331 0.118 0 0 0;0.002 0.335 -.042 -.077 0.057 -.057 0.768 -.355 -.386 2.301 2.356 0.932 0.46 0.114 0 0.25 0 1 0 -.425 0.551 0.087 0 0 0;-.028 0.341 -.034 -.083 0.053 -.056 0.794 -.288 -.397 2.268 2.316 0.944 0.448 0.163 0 0.25 0 1 0 -.252 0.669 0.071 0 0 0;-.055 0.343 -.028 -.088 0.05 -.055 0.816 -.227 -.402 2.232 2.275 0.956 0.433 0.208 0 0.25 0 1 0 -.157 0.724 0.055 0 0 0;-.081 0.345 -.023 -.092 0.048 -.054 0.833 -.173 -.403 2.196 2.232 0.966 0.416 0.248 0 0.25 0 1 0 -.094 0.74 0.039 0 0 0;-.104 0.345 -.019 -.095 0.045 -.054 0.847 -.125 -.402 2.158 2.188 0.974 0.397 0.283 0 0.25 0 1 0 -.039 0.717 0.031 0 0 0;-.124 0.345 -.017 -.099 0.043 -.054 0.857 -.085 -.401 2.119 2.143 0.981 0.377 0.314 0 0.25 0 1 0 -.016 0.677 0.024 0 0 0;-.143 0.345 -.016 -.101 0.041 -.054 0.866 -.052 -.399 2.078 2.096 0.986 0.356 0.341 0 0.25 0 1 0 -.016 0.677 0.024 0 0 0;-.159 0.345 -.015 -.104 0.04 -.054 0.873 -.026 -.398 2.035 2.048 0.99 0.335 0.365 0 0.25 0 1 0 0.024 0.575 0.008 0 0 0;-.173 0.346 -.016 -.107 0.039 -.054 0.878 -.006 -.397 1.992 1.999 0.992 0.312 0.386 0 0.25 0 1 0 0.031 0.48 0 0 0 0;-.186 0.348 -.017 -.109 0.039 -.054 0.883 0.008 -.398 1.947 1.948 0.995 0.289 0.405 0 0.25 0 1 0 0.039 0.402 0.008 0 0 0;-.197 0.35 -.019 -.111 0.039 -.054 0.888 0.019 -.4 1.9 1.896 0.996 0.265 0.422 0 0.25 0 1 0 0.039 0.331 0 0 0 0;-.207 0.353 -.022 -.113 0.039 -.054 0.892 0.025 -.403 1.852 1.842 0.997 0.239 0.438 0 0.25 0 1 0 0.039 0.26 0 0 0 0;-.217 0.356 -.025 -.116 0.039 -.054 0.895 0.028 -.407 1.803 1.787 0.998 0.211 0.452 0 0.25 0 1 0 0.039 0.205 0 0 0 0;-.226 0.36 -.028 -.118 0.04 -.054 0.899 0.03 -.412 1.752 1.731 0.999 0.181 0.465 0 0.25 0 1 0 0.031 0.15 0 0 0 0;-.235 0.364 -.031 -.12 0.04 -.054 0.902 0.03 -.418 1.699 1.673 0.999 0.149 0.477 0 0.25 0 1 0 0.031 0.11 0 0 0 0;-.236 0.29 -.029 1.125 0.116 -.166 -.107 0.204 -.378 1.647 1.614 0.997 0.008 0.499 0 0.25 0 1 0 -1 1 -.528 0 0 0;-.161 0.287 -.058 1.084 0.13 -.326 -.164 0.15 -.393 1.596 1.553 0.969 -.016 0.493 0 0.25 0 1 0 -1 1 1 0 0 0;-.089 0.29 -.095 1.035 0.134 -.45 -.213 0.118 -.391 1.544 1.491 0.931 -.036 0.486 0 0.25 0 1 0 -1 1 1 0 0 0;-.117 0.281 -.082 -.471 -.129 0.25 -.254 0.107 -.38 1.491 1.437 0.896 -.051 0.484 0 0.25 0 1 0 -1 1 1 0 0 0;-.163 0.271 -.042 -.449 -.139 0.285 -.289 0.112 -.364 1.436 1.384 0.869 -.06 0.486 0 0.25 0 1 0 -1 1 0.37 0 0 0;-.199 0.26 0.006 -.428 -.147 0.312 -.319 0.123 -.347 1.379 1.329 0.842 -.061 0.49 0 0.25 0 1 0 1 1 0.102 0 0 0;-.228 0.25 0.061 -.402 -.153 0.343 -.351 0.137 -.322 1.322 1.274 0.802 -.056 0.493 0 0.25 0 1 0 1 1 0.039 0 0 0;-.245 0.24 0.122 -.37 -.155 0.377 -.383 0.154 -.289 1.263 1.216 0.745 -.046 0.496 0 0.25 0 1 0 1 1 -.008 0 0 0;-.248 0.231 0.189 -.331 -.153 0.413 -.415 0.174 -.247 1.202 1.158 0.669 -.03 0.498 0 0.25 0 1 0 1 1 -.008 0 0 0;-.235 0.225 0.261 -.283 -.148 0.449 -.442 0.197 -.195 1.141 1.098 0.57 -.008 0.499 0 0.25 0 1 0 1 1 -.071 0 0 0;-.202 0.221 0.334 -.225 -.141 0.483 -.462 0.223 -.134 1.078 1.037 0.449 0.019 0.499 0 0.25 0 1 0 1 1 -.165 0 0 0;-.146 0.22 0.403 -.157 -.13 0.512 -.471 0.254 -.065 1.013 0.974 0.305 0.049 0.497 0 0.25 0 1 0 1 1 -.354 0 0 0;-.067 0.226 0.461 -.079 -.112 0.534 -.465 0.29 0.007 0.948 0.91 0.144 0.08 0.49 0 0.25 0 1 0 1 1 -1 0 0 0;0.026 0.244 0.498 0 -.082 0.545 -.445 0.329 0.064 0.881 0.845 -.005 0.106 0.478 0 0.25 0 1 0 -.102 1 -1 0 0 0;0.123 0.273 0.512 0.072 -.041 0.544 -.412 0.375 0.098 0.812 0.778 -.121 0.126 0.456 0 0.25 0 1 0 -1 1 -1 0 0 0;0.221 0.31 0.505 0.135 0.006 0.532 -.372 0.426 0.105 0.743 0.71 -.197 0.14 0.421 0 0.25 0 1 0 -1 1 -1 0 0 0;0.317 0.348 0.48 0.191 0.054 0.511 -.327 0.476 0.088 0.672 0.64 -.228 0.148 0.372 0 0.25 0 1 0 -1 1 -1 0 0 0;0.408 0.382 0.443 0.237 0.1 0.483 -.28 0.522 0.047 0.6 0.569 -.215 0.151 0.308 0 0.25 0 1 0 -1 0.937 -1 0 0 0;0.495 0.408 0.396 0.277 0.141 0.449 -.231 0.557 -.014 0.526 0.497 -.161 0.149 0.232 0 0.25 0 1 0 -1 0.504 -1 0 0 0;0.576 0.426 0.345 0.31 0.178 0.411 -.184 0.577 -.091 0.451 0.424 -.071 0.143 0.147 0 0.25 0 1 0 -1 0.126 -1 0 0 0;0.65 0.439 0.291 0.336 0.211 0.371 -.141 0.579 -.18 0.375 0.349 0.047 0.132 0.054 0 0.25 0 1 0 -1 -.268 -1 0 0 0;0.717 0.449 0.237 0.356 0.242 0.328 -.103 0.56 -.276 0.297 0.272 0.187 0.119 -.041 0 0.25 0 1 0 -1 -.756 -1 0 0 0;0.777 0.457 0.186 0.371 0.27 0.285 -.07 0.518 -.373 0.218 0.194 0.338 0.106 -.137 0 0.25 0 1 0 -1 -1 -.417 0 0 0;0.853 0.396 0.186 0.716 -.748 0.879 -.04 0.461 -.46 0.138 0.216 0.483 0.094 -.222 0 0.25 0 1 0 -1 -1 -.417 0 0 0;0.914 0.302 0.275 0.36 -.173 0.827 0.181 0.042 -.342 0.081 0.262 0.722 0.093 -.349 0 0.25 0 1 0 -1 -1 -.417 0 0 0;0.922 0.301 0.383 0.246 0.062 0.737 0.225 -.096 -.22 0.058 0.305 0.854 0.086 -.419 0 0.25 0 1 0 0 0 0 0 0 0;0.931 0.385 0.401 0.216 0.223 0.626 0.234 -.145 -.127 0.046 0.348 0.947 0.071 -.469 0 0.25 0 1 0 -1 0 1 0 1 0;0.947 0.475 0.376 0.199 0.295 0.53 0.244 -.137 -.074 0.037 0.389 0.989 0.052 -.492 0 0.25 1 1 0 -1 0 1 0 1 0;0.965 0.532 0.367 0.176 0.285 0.441 0.261 -.099 -.028 0.032 0.428 0.999 0.029 -.499 0 0.25 1 1 0 -1 0 1 0 1 0;0.981 0.56 0.383 0.154 0.242 0.377 0.278 -.059 0.005 0.031 0.467 1 0.002 -.5 0 0.25 1 1 0 -1 0 1 0 1 0;0.996 0.574 0.411 0.133 0.204 0.355 0.295 -.032 0.011 0.032 0.503 1 -.027 -.499 0 0.25 1 1 0 -1 0 1 0 1 0;1.008 0.587 0.439 0.111 0.183 0.341 0.311 -.017 0.01 0.033 0.538 1 -.057 -.497 0 0.25 1 1 0 -1 0 1 0 1 0;1.018 0.599 0.467 0.09 0.171 0.328 0.327 -.009 0.009 0.033 0.572 1 -.086 -.492 0 0.25 1 1 0 -1 0 1 0 1 0;1.025 0.611 0.493 0.07 0.165 0.314 0.342 -.005 0.007 0.034 0.604 1 -.116 -.486 0 0.25 1 1 1 0 1 1 0 1 0;1.045 0.599 0.518 0.06 0.131 0.301 0.351 0.011 0.007 0.034 0.634 1 -.156 -.475 0 0.25 1 1 1 0 1 1 0 1 0;1.078 0.556 0.543 0.051 0.102 0.286 0.363 0.013 0.007 0.034 0.664 1 -.204 -.456 0 0.25 1 1 1 0 1 1 0 1 0;1.113 0.497 0.566 0.041 0.082 0.272 0.375 0.004 0.006 0.034 0.691 1 -.255 -.43 0 0.25 1 1 0 -1 0 1 0 1 0;1.134 0.46 0.589 0.025 0.079 0.257 0.389 -.01 0.007 0.034 0.718 1 -.293 -.405 0 0.25 1 1 0 -1 0 1 0 1 0;1.145 0.442 0.609 0.009 0.07 0.242 0.401 -.011 0.007 0.034 0.742 1 -.321 -.384 0 0.25 1 1 0 -1 0 1 0 1 0;1.149 0.435 0.629 -.008 0.06 0.227 0.414 -.009 0.007 0.034 0.766 1 -.342 -.364 0 0.25 1 1 0 -1 0 1 0 1 0;1.151 0.432 0.647 -.024 0.053 0.212 0.426 -.006 0.007 0.034 0.787 1 -.36 -.347 0 0.25 1 1 0 -1 0 1 0 1 0;1.149 0.432 0.664 -.04 0.048 0.197 0.438 -.004 0.007 0.034 0.808 1 -.375 -.33 0 0.25 1 1 0 -1 0 1 0 1 0;1.146 0.434 0.68 -.055 0.045 0.182 0.45 -.003 0.007 0.034 0.827 1 -.388 -.315 0 0.25 1 1 0 -1 0 1 0 1 0;1.141 0.436 0.694 -.071 0.043 0.167 0.461 -.002 0.008 0.034 0.844 1 -.4 -.3 0 0.25 1 1 0 -1 0 1 0 1 0;1.135 0.439 0.707 -.085 0.042 0.153 0.472 -.001 0.008 0.034 0.86 1 -.41 -.287 0 0.25 1 1 0 -1 0 1 0 1 0;1.127 0.442 0.719 -.099 0.041 0.138 0.482 -.001 0.008 0.034 0.874 1 -.418 -.274 0 0.25 1 1 0 -1 0 1 0 1 0
-.238 -.168 0.53 -.004 0.057 -.293 0.554 -.024 0.009 0.034 0.675 1 -.423 -.267 0.152 0.25 1 0 -1 -1 -1 1 0 0 0;-.231 -.172 0.505 0.007 0.064 -.307 0.544 -.007 0.009 0.034 0.645 1 -.415 -.278 0.152 0.25 1 0 0 0 0 -1 0 0 0;-.225 -.173 0.479 0.016 0.064 -.321 0.535 0.008 0.009 0.034 0.613 1 -.411 -.284 0.152 0.25 1 0 0 0 0 -1 0 0 0;-.221 -.17 0.452 0.026 0.071 -.335 0.527 0.01 0.009 0.034 0.58 1 -.411 -.285 0.152 0.25 1 0 0 0 0 -1 0 0 0;-.216 -.167 0.423 0.033 0.094 -.349 0.52 0 0.009 0.034 0.546 1 -.41 -.286 0.152 0.25 1 0 -1 0 -1 0 0 0 1;-.206 -.165 0.393 0.033 0.125 -.363 0.517 -.001 0.009 0.034 0.51 1 -.402 -.297 0.152 0.25 1 0 -1 0 -1 0 0 0 1;-.194 -.164 0.362 0.028 0.154 -.377 0.514 0.006 0.009 0.034 0.473 1 -.389 -.314 0.152 0.25 1 0 -1 0 -1 0 0 0 1;-.181 -.162 0.33 0.02 0.183 -.391 0.51 0.02 0.009 0.034 0.434 1 -.372 -.334 0.152 0.25 1 -1 -1 0 -1 0 0 0 0;-.166 -.157 0.297 0.068 0.211 -.404 0.462 0.034 0.008 0.034 0.394 1 -.352 -.355 0.152 0.25 1 -1 -1 0 -1 0 0 0 0;-.147 -.148 0.263 0.118 0.248 -.418 0.41 0.04 0.007 0.034 0.353 1 -.332 -.374 0.152 0.25 1 -1 -1 0 -1 0 0 0 0;-.126 -.134 0.228 0.155 0.293 -.431 0.366 0.038 0.006 0.034 0.31 1 -.311 -.392 0.152 0.25 1 0 -1 -1 -1 1 0 0 0;-.105 -.114 0.191 0.148 0.343 -.445 0.352 0.031 0.006 0.034 0.266 1 -.288 -.409 0.152 0.25 1 0 -1 -1 -1 1 0 0 0;-.087 -.126 0.203 -.078 -.197 0.046 0.341 0.051 -.003 0.032 0.268 0.999 -.248 -.434 0.152 0.25 1 0 -1 -1 -1 1 0 0 0;-.081 -.151 0.204 -.061 -.152 0.028 0.335 0.044 0.001 0.033 0.272 1 -.211 -.453 0.152 0.25 1 1 -1 0 -1 0 0 0 1;-.073 -.171 0.203 -.062 -.116 0.014 0.341 0.043 0.003 0.033 0.274 1 -.173 -.469 0.152 0.25 1 1 -1 0 -1 0 0 0 1;-.063 -.186 0.202 -.064 -.087 -.001 0.345 0.049 0.004 0.034 0.275 1 -.135 -.481 0.152 0.25 1 1 -1 0 -1 0 0 0 1;-.051 -.198 0.2 -.057 -.065 -.015 0.339 0.06 0.005 0.034 0.274 1 -.095 -.491 0.152 0.25 1 0 -1 -1 -1 0 0 0 0;-.037 -.206 0.198 -.04 -.037 -.029 0.324 0.066 0.006 0.034 0.272 1 -.055 -.497 0.152 0.25 1 0 -1 -1 -1 0 0 0 0;-.021 -.21 0.195 -.025 -.003 -.042 0.308 0.067 0.006 0.034 0.269 1 -.017 -.5 0.152 0.25 1 1 -1 0 -1 0 0 0 0;-.006 -.209 0.191 -.038 0.038 -.057 0.312 0.061 0.005 0.034 0.264 1 0.022 -.5 0.152 0.25 1 1 -1 0 -1 0 0 0 0;0.009 -.203 0.186 -.056 0.08 -.071 0.315 0.054 0.005 0.034 0.257 1 0.061 -.496 0.152 0.25 1 1 -1 0 -1 0 0 0 0;0.021 -.193 0.18 -.078 0.122 -.086 0.32 0.047 0.005 0.034 0.249 1 0.101 -.49 0.152 0.25 1 1 -1 0 -1 0 0 0 0;0.031 -.177 0.172 -.104 0.163 -.1 0.326 0.04 0.005 0.034 0.24 1 0.139 -.48 0.152 0.25 1 1 -1 0 -1 0 0 0 0;0.034 -.165 0.175 -.118 -.06 0.11 0.333 0.042 -.005 0.033 0.239 1 0.175 -.468 0.152 0.25 1 1 -1 0 -1 0 0 0 0;0.039 -.171 0.184 -.103 -.12 0.116 0.34 0.03 0.009 0.033 0.251 1 0.207 -.455 0.152 0.25 1 1 -1 0 -1 0 0 0 0;0.046 -.176 0.192 -.108 -.079 0.099 0.348 0.021 0.01 0.033 0.262 1 0.24 -.439 0.152 0.25 1 1 -1 0 -1 0 0 0 0;0.052 -.176 0.2 -.118 -.04 0.085 0.357 0.015 0.009 0.034 0.271 1 0.272 -.42 0.152 0.25 1 1 -1 0 -1 0 0 0 0;0.056 -.173 0.202 -.127 -.014 -.126 0.364 0.017 0.156 0.039 0.279 1 0.301 -.399 0.152 0.25 1 0 0 0 0 -1 1 0 1;0.055 -.171 0.19 -.127 -.009 -.151 0.364 0.029 0.164 0.059 0.286 1 0.318 -.385 0.152 0.25 1 0 0 0 0 -1 1 0 1;0.052 -.168 0.177 -.127 -.013 -.18 0.362 0.044 0.174 0.081 0.291 1 0.331 -.375 0.152 0.25 0 0 0 0 0 -1 1 0 1;0.045 -.16 0.186 -.11 -.177 -.01 0.359 0.074 0.173 0.103 0.306 0.995 0.34 -.364 0.152 0.25 0 0 0 0 0 -1 1 0 1;0.048 -.14 0.205 0.26 0.118 -.054 0.082 -.117 0.203 0.126 0.325 0.974 0.349 -.345 0.152 0 0 0 0 1 0 -1 1 0 1;0.093 -.082 0.216 0.249 0.107 -.105 0.104 -.072 0.205 0.148 0.343 0.901 0.37 -.309 0.152 0 0 -1 -1 0 -1 0 0 0 0;0.138 -.031 0.205 0.214 -.053 0.129 0.14 -.033 0.176 0.167 0.361 0.784 0.39 -.278 0.152 0 0 0 -1 0 -1 0 0 0 0;0.187 0.005 0.202 0.322 -.094 0.229 0.159 -.007 0.153 0.185 0.391 0.62 0.41 -.247 0.152 0 0 0 -1 0 -1 0 0 0 0;0.245 0.037 0.182 0.354 -.052 0.19 0.177 0.012 0.121 0.201 0.421 0.426 0.433 -.218 0.152 0 0 1 -1 0 -1 0 0 0 0;0.303 0.071 0.143 0.411 0.078 0.16 0.167 -.05 0.067 0.209 0.451 0.212 0.452 -.194 0.151 0 0 1 -1 1 -1 1 0 1 0;0.356 0.102 0.083 0.415 0.127 0.076 0.184 -.068 0.043 0.21 0.478 -.002 0.465 -.179 0.148 0 0 1 0 0 0 1 0 1 0;0.397 0.122 0.001 0.396 0.133 -.016 0.204 -.072 0.021 0.21 0.504 -.211 0.468 -.175 0.145 0 0 1 0 0 0 1 0 1 0;0.421 0.125 -.092 0.36 0.12 -.098 0.221 -.077 -.001 0.21 0.529 -.404 0.462 -.181 0.142 0 0 1 0 -1 1 1 1 1 0;0.438 0.106 -.164 0.324 0.088 -.145 0.236 -.084 -.004 0.209 0.552 -.585 0.454 -.198 0.14 0 0 1 0 -1 -1 1 1 1 0;0.455 0.071 -.216 0.291 0.049 -.168 0.253 -.087 0.006 0.209 0.574 -.744 0.45 -.212 0.137 0 0 1 0 -1 -1 1 1 1 0;0.472 0.027 -.251 0.261 0.009 -.172 0.27 -.084 0.022 0.208 0.594 -.866 0.451 -.216 0.134 0 0 1 0 -1 -1 1 1 1 0;0.49 -.025 -.27 0.233 -.028 -.164 0.289 -.076 0.04 0.207 0.613 -.947 0.453 -.21 0.131 0 0 1 0 -1 -1 1 1 1 0;0.519 -.097 -.28 0.701 -.175 0.017 -.069 0.01 -.078 0.211 0.63 -.984 0.45 -.211 0.129 0 0 1 0 -1 -1 1 1 1 0;0.524 -.137 -.263 0.182 -.085 -.12 0.325 -.043 0.07 0.206 0.646 -.973 0.458 -.169 0.126 0 0 1 0 -1 -1 1 1 1 0;0.541 -.191 -.236 0.157 -.102 -.09 0.342 -.02 0.08 0.205 0.661 -.919 0.46 -.136 0.123 0 0 1 0 -1 -1 1 1 1 0;0.556 -.238 -.196 0.133 -.111 -.058 0.36 0.005 0.084 0.204 0.674 -.822 0.461 -.097 0.12 0 0 1 0 -1 -1 1 1 1 0;0.57 -.276 -.142 0.109 -.112 -.025 0.377 0.031 0.082 0.204 0.685 -.682 0.462 -.052 0.117 0 0 1 0 -1 -1 0 1 1 0;0.582 -.302 -.077 0.084 -.105 0.006 0.393 0.057 0.074 0.203 0.695 -.506 0.462 -.004 0.115 0 0 1 0 -1 -1 0 1 1 0;0.589 -.314 -.039 0.061 -.091 0.028 0.412 0.079 0.037 0.202 0.704 -.32 0.471 0.042 0.112 0 0 1 0 0 -1 0 1 1 0;0.594 -.32 -.03 0.04 -.08 0.041 0.428 0.094 -.014 0.201 0.711 -.163 0.481 0.073 0.109 0 0 1 0 -1 -1 0 1 1 0;0.601 -.317 -.021 0.02 -.073 0.05 0.439 0.109 -.055 0.2 0.717 -.039 0.485 0.096 0.106 0 0 1 0 -1 -1 0 0 1 0;0.61 -.306 -.015 0.002 -.067 0.058 0.446 0.124 -.096 0.197 0.721 0.064 0.485 0.118 0.104 0 0 1 0 -1 -1 0 0 1 0;0.621 -.287 -.014 -.017 -.061 0.065 0.45 0.142 -.135 0.193 0.724 0.148 0.48 0.14 0.101 0 0 1 0 -1 -1 0 0 1 0;0.632 -.262 -.015 -.034 -.057 0.071 0.449 0.162 -.172 0.188 0.725 0.213 0.472 0.163 0.098 0 0 1 0 -1 0 0 1 1 0;0.64 -.236 -.019 -.052 -.054 0.078 0.446 0.18 -.207 0.183 0.725 0.263 0.461 0.184 0.095 0 0 1 0 -1 0 0 1 1 0;0.644 -.211 -.024 -.071 -.052 0.084 0.441 0.196 -.24 0.178 0.724 0.299 0.449 0.201 0.092 0 0 1 0 -1 0 0 1 1 0;0.645 -.189 -.03 -.089 -.051 0.09 0.435 0.211 -.27 0.172 0.721 0.326 0.436 0.217 0.09 0 0 1 0 -1 0 -1 1 1 0;0.643 -.169 -.031 -.108 -.049 0.097 0.429 0.218 -.303 0.165 0.716 0.364 0.423 0.227 0.087 0 0 1 0 -1 0 0 1 1 0;0.638 -.15 -.029 -.128 -.047 0.104 0.423 0.218 -.336 0.159 0.71 0.404 0.41 0.234 0.084 0 0 1 0 0 0 -1 1 1 0;0.631 -.134 -.022 -.147 -.042 0.112 0.419 0.21 -.369 0.152 0.703 0.451 0.398 0.236 0.081 0 0 1 0 0 0 0 1 1 0;0.621 -.117 -.014 -.168 -.038 0.119 0.415 0.196 -.4 0.145 0.694 0.495 0.386 0.234 0.079 0 0 1 0 1 -1 0 1 1 0;0.61 -.097 -.012 -.187 -.036 0.127 0.406 0.187 -.432 0.138 0.684 0.519 0.37 0.236 0.076 0 0 1 0 1 0 0 1 1 0;0.596 -.076 -.021 -.203 -.036 0.138 0.39 0.18 -.467 0.132 0.673 0.522 0.35 0.239 0.073 0 0 1 0 1 0 0 1 1 0;0.579 -.058 -.038 -.218 -.036 0.153 0.366 0.173 -.503 0.126 0.66 0.505 0.325 0.242 0.07 0 0 1 0 1 0 0 1 1 0;0.56 -.041 -.033 -.256 -.016 0.137 0.372 0.127 -.514 0.122 0.645 0.528 0.309 0.227 0.067 0 0 1 0 0 -1 0 1 1 0;0.539 -.02 -.017 -.279 -.015 0.138 0.378 0.093 -.53 0.12 0.629 0.559 0.299 0.214 0.065 0 0 1 0 1 0 1 0 1 0;0.515 0 -.01 -.301 -.019 0.143 0.377 0.082 -.546 0.118 0.612 0.561 0.286 0.216 0.062 0 0 1 0 1 0 0 0 1 0;0.488 0.018 -.011 -.32 -.026 0.152 0.369 0.075 -.564 0.116 0.593 0.546 0.267 0.221 0.059 0 0 1 0 1 1 1 0 1 0;0.459 0.03 -.016 -.337 -.036 0.166 0.353 0.086 -.584 0.115 0.573 0.514 0.244 0.238 0.056 0 0 1 0 1 0 1 0 1 0;0.429 0.039 -.022 -.35 -.052 0.183 0.329 0.119 -.603 0.115 0.552 0.467 0.216 0.27 0.054 0 0 1 0 -1 1 1 0 1 0;0.397 0.044 -.021 -.365 -.073 0.194 0.308 0.17 -.611 0.115 0.529 0.423 0.192 0.312 0.051 0 0 1 0 -1 -1 1 0 1 0;0.364 0.048 -.011 -.38 -.102 0.197 0.293 0.238 -.604 0.116 0.504 0.388 0.17 0.361 0.048 0 0 1 0 -1 -1 -1 0 1 0;0.329 0.052 0.01 -.401 -.124 0.189 0.297 0.273 -.596 0.118 0.478 0.393 0.154 0.392 0.045 0 0 1 0 -1 -1 -1 0 1 0;0.291 0.055 0.036 -.425 -.14 0.177 0.314 0.278 -.593 0.12 0.451 0.428 0.137 0.41 0.042 0 0 -1 1 0 1 0 0 0 1;0.28 0.06 0.046 0.225 0.104 0.037 0.256 0.254 -.602 0.118 0.445 0.434 0.116 0.42 0.042 0 0 1 0 -1 1 0.441 0 0 0;0.299 0.071 0.042 0.223 0.106 0.031 0.237 0.232 -.619 0.114 0.462 0.419 0.098 0.431 0.042 0 0 1 0 -1 1 0.441 0 0 0;0.318 0.078 0.043 0.222 0.104 0.03 0.229 0.223 -.627 0.107 0.478 0.417 0.085 0.448 0.042 0 0 0 -1 -1 -1 0 0 0 0;0.332 0.08 0.064 0.181 0.104 0.006 0.292 0.216 -.587 0.104 0.492 0.473 0.084 0.467 0.042 0 0 0 -1 -1 -1 -1 0 0 0;0.34 0.09 0.094 0.18 0.104 0.02 0.336 0.197 -.57 0.1 0.505 0.552 0.067 0.482 0.042 0 0 0 -1 -1 -1 1 0 0 0;0.342 0.104 0.131 0.175 0.105 0.038 0.385 0.19 -.542 0.095 0.516 0.637 0.029 0.495 0.042 0 0 0 -1 -1 -1 -1 0 0 0;0.339 0.121 0.17 0.175 0.138 0.056 0.434 0.145 -.509 0.088 0.526 0.72 -.023 0.499 0.042 0 0 0 -1 -1 -1 0 0 0 0;0.333 0.128 0.217 0.174 0.176 0.079 0.493 0.082 -.462 0.079 0.534 0.804 -.073 0.494 0.042 0 0 1 -1 0 -1 0 0 0 0;0.313 0.124 0.279 0.167 0.182 0.108 0.563 0.038 -.383 0.068 0.541 0.891 -.123 0.482 0.042 0 0 1 -1 0 -1 0 0 0 0;0.277 0.121 0.343 0.151 0.17 0.133 0.622 0.006 -.282 0.056 0.546 0.958 -.178 0.465 0.042 0 0 1 -1 0 -1 0 0 0 0;0.226 0.125 0.4 0.129 0.152 0.152 0.663 -.013 -.17 0.044 0.55 0.994 -.232 0.442 0.042 0 0 1 -1 0 -1 0 0 0 0;0.187 0.137 0.434 0.109 0.162 0.09 0.679 -.026 -.045 0.034 0.553 1 -.284 0.412 0.042 0.25 1 1 -1 0 -1 0 0 0 0;0.183 0.157 0.441 0.102 0.177 0.012 0.68 -.016 0.019 0.032 0.554 0.999 -.336 0.37 0.042 0.25 1 1 -1 0 -1 0 0 0 0;0.185 0.182 0.439 0.091 0.205 -.013 0.682 -.001 0.022 0.032 0.553 1 -.383 0.322 0.042 0.25 1 1 -1 0 -1 0 0 0 1
0.049 0.199 0.33 -.1 -.063 0.039 0.577 -.028 0.01 0.034 0.429 1 0.382 0.322 0.102 0.25 1 1 0 0 0 0 0 0 0;0.043 0.192 0.333 -.11 -.083 0.025 0.583 -.021 0.01 0.034 0.432 1 0.385 0.319 0.102 0.25 1 0 0 0 0 1 1 0 1;0.036 0.184 0.317 -.112 -.096 -.195 0.583 -.016 0.164 0.054 0.434 1 0.385 0.319 0.102 0.25 1 0 0 0 0 1 1 0 1;0.028 0.175 0.3 -.114 -.098 -.222 0.583 -.018 0.173 0.075 0.434 1 0.385 0.319 0.102 0.25 0 0 0 0 0 1 1 0 1;0.019 0.156 0.286 -.115 -.089 -.25 0.583 -.029 0.18 0.098 0.433 0.999 0.384 0.319 0.102 0.25 0 0 0 -1 0 1 0 0 0;0.008 0.115 0.276 -.114 -.547 -.319 0.582 0.314 0.218 0.12 0.431 0.992 0.384 0.316 0.102 0 0 0 0 0 0 1 1 0 1;-.004 0.005 0.259 -.113 -.449 -.446 0.581 0.25 0.284 0.14 0.427 0.929 0.383 0.292 0.102 0 0 0 0 0 0 1 0 0 0;-.014 -.088 0.206 -.114 -.321 -.546 0.581 0.175 0.331 0.159 0.421 0.805 0.383 0.25 0.102 0 0 0 1 0 1 0 0 0 0;-.026 -.142 0.213 -.17 -.366 0.335 0.592 0.138 0.278 0.171 0.475 0.724 0.388 0.218 0.102 0 0 1 -1 0 -1 0 0 0 1;-.039 -.226 0.192 -.176 -.436 0.237 0.6 0.075 0.293 0.181 0.535 0.535 0.389 0.157 0.101 0 0 1 0 1 -1 -1 1 1 0;-.053 -.308 0.145 -.199 -.54 0.148 0.619 0.064 0.282 0.186 0.594 0.321 0.387 0.091 0.099 0 0 1 0 1 -1 -1 1 1 0;-.067 -.381 0.07 -.218 -.569 0.017 0.637 0.018 0.288 0.186 0.651 0.09 0.385 0.021 0.096 0 0 1 0 1 -1 -1 1 1 0;-.082 -.434 -.031 -.236 -.548 -.116 0.655 -.041 0.286 0.185 0.707 -.147 0.384 -.05 0.093 0 0 1 0 -1 -1 -1 1 1 0;-.098 -.457 -.152 -.254 -.495 -.237 0.673 -.099 0.269 0.184 0.761 -.376 0.383 -.12 0.09 0 0 1 0 -1 -1 -1 1 1 0;-.115 -.444 -.284 -.273 -.416 -.339 0.692 -.152 0.239 0.183 0.813 -.583 0.383 -.184 0.087 0 0 1 0 -1 -1 -1 1 1 0;-.134 -.393 -.416 -.294 -.318 -.416 0.712 -.196 0.198 0.182 0.865 -.758 0.383 -.238 0.085 0 0 1 0 -1 -1 -1 1 1 0;-.156 -.303 -.536 -.315 -.207 -.467 0.732 -.229 0.147 0.181 0.914 -.89 0.384 -.281 0.082 0 0 1 0 -1 -1 -1 1 1 0;-.181 -.178 -.634 -.338 -.092 -.489 0.752 -.249 0.091 0.18 0.963 -.972 0.384 -.308 0.079 0 0 1 0 -1 -1 -1 1 1 0;-.209 -.024 -.699 -.363 0.022 -.483 0.773 -.255 0.031 0.179 1.009 -1 0.385 -.318 0.076 0 0 1 0 -1 -1 -1 1 1 0;-.241 0.15 -.723 -.388 0.129 -.451 0.793 -.248 -.028 0.178 1.055 -.971 0.385 -.312 0.074 0 0 1 0 -1 0 -1 1 1 0;-.275 0.338 -.699 -.407 0.226 -.394 0.807 -.232 -.086 0.177 1.098 -.885 0.383 -.29 0.072 0 0 1 0 -1 1 1 0 0 0;-.307 0.533 -.616 -.409 0.312 -.312 0.807 -.206 -.143 0.176 1.141 -.737 0.378 -.249 0.072 0 0 1 0 -1 1 1 0 0 0;-.336 0.707 -.476 -.409 0.372 -.213 0.806 -.169 -.192 0.175 1.181 -.54 0.373 -.192 0.072 0 0 1 0 -1 1 1 0 0 0;-.364 0.842 -.288 -.408 0.404 -.105 0.806 -.121 -.23 0.174 1.221 -.307 0.368 -.12 0.072 0 0 1 0 -1 1 1 0 0 0;-.39 0.925 -.063 -.407 0.406 0.003 0.807 -.065 -.254 0.173 1.259 -.053 0.363 -.038 0.072 0 0 1 0 -1 1 1 0 0 0;-.45 0.931 0.16 -.349 0.372 0.09 0.748 0.019 -.268 0.172 1.295 0.171 0.352 0.054 0.072 0 0 1 0 1 1 1 1 0 0;-.489 0.908 0.347 -.354 0.343 0.161 0.745 0.068 -.271 0.169 1.33 0.35 0.343 0.124 0.072 0 0 1 0 1 1 1 0 0 0;-.517 0.852 0.532 -.372 0.306 0.225 0.756 0.11 -.266 0.165 1.363 0.517 0.334 0.189 0.069 0 0 1 0 1 1 1 0 1 0;-.538 0.764 0.708 -.392 0.261 0.281 0.772 0.144 -.255 0.16 1.395 0.667 0.328 0.246 0.067 0 0 1 0 1 1 1 0 1 0;-.554 0.646 0.869 -.41 0.211 0.328 0.791 0.17 -.238 0.153 1.425 0.793 0.325 0.294 0.064 0 0 1 0 1 1 1 0 0 0;-.569 0.501 1.008 -.411 0.156 0.364 0.799 0.186 -.219 0.145 1.454 0.891 0.325 0.33 0.063 0 0 1 0 1 1 1 0 0 0;-.584 0.335 1.119 -.407 0.1 0.39 0.805 0.194 -.198 0.135 1.482 0.958 0.329 0.354 0.063 0 0 1 0 1 1 1 0 0 0;-.603 0.153 1.2 -.405 0.044 0.404 0.812 0.193 -.176 0.124 1.508 0.992 0.336 0.365 0.063 0 0 1 0 1 1 1 1 0 0;-.63 -.034 1.246 -.405 -.01 0.409 0.82 0.185 -.156 0.112 1.532 0.993 0.345 0.362 0.063 0 0 1 0 1 -1 -1 0 0 0;-.66 -.161 1.272 -.406 -.043 0.407 0.826 0.173 -.15 0.098 1.555 0.975 0.351 0.353 0.063 0 0 1 0 1 -1 -1 0 0 0;-.675 -.224 1.307 -.402 -.056 0.411 0.828 0.161 -.166 0.082 1.577 0.959 0.354 0.348 0.063 0 0 1 0 1 1 -1 0 0 0;-.698 -.206 1.35 -.4 -.017 0.404 0.832 0.11 -.178 0.067 1.597 0.955 0.362 0.34 0.063 0 0 1 0 1 1 -1 0 0 0;-.757 -.092 1.38 -.406 0.062 0.372 0.839 0.03 -.162 0.052 1.616 0.97 0.37 0.332 0.063 0 0 1 0 1 1 -1 0 0 0;-.845 0.122 1.374 -.399 0.148 0.294 0.83 -.041 -.102 0.041 1.633 0.993 0.373 0.332 0.063 0.25 1 -1 0 0 0 0 0 0 0;-.912 0.266 1.352 -.326 0.159 0.208 0.773 -.053 -.038 0.034 1.649 0.999 0.371 0.335 0.063 0.25 1 -1 0 0 0 0 0 0 0;-.949 0.332 1.344 -.249 0.134 0.138 0.714 -.038 0.008 0.032 1.663 1 0.366 0.34 0.063 0.25 1 -1 0 0 0 0 0 0 0;-.962 0.355 1.353 -.169 0.101 0.114 0.654 -.02 0.016 0.032 1.676 1 0.361 0.346 0.063 0.25 1 -1 1 0 1 0 0 0 0;-.961 0.39 1.362 -.085 0.065 0.101 0.593 -.008 0.015 0.033 1.687 1 0.363 0.344 0.063 0.25 1 -1 1 0 1 0 0 0 0;-.945 0.435 1.37 -.002 0.032 0.09 0.532 -.007 0.012 0.034 1.697 1 0.37 0.336 0.063 0.25 1 -1 1 0 1 0 0 0 0;-.919 0.479 1.377 0.08 0.01 0.078 0.47 -.015 0.01 0.034 1.705 1 0.379 0.326 0.063 0.25 1 -1 -1 0 -1 0 0 0 0;-.904 0.489 1.383 0.163 0.016 0.066 0.407 -.025 0.008 0.034 1.712 1 0.377 0.329 0.063 0.25 1 -1 -1 0 -1 0 0 0 0;-.895 0.474 1.388 0.245 0.024 0.054 0.346 -.021 0.006 0.034 1.718 1 0.365 0.342 0.063 0.25 1 -1 -1 0 -1 0 0 0 0;-.886 0.448 1.392 0.325 0.04 0.041 0.285 -.015 0.005 0.034 1.722 1 0.348 0.359 0.063 0.25 1 0 1 0 1 -1 0 0 0;-.862 0.442 1.394 0.345 0.016 0.027 0.269 0.008 0.005 0.034 1.725 1 0.34 0.367 0.063 0.25 1 0 1 0 1 -1 0 0 0;-.823 0.459 1.396 0.363 -.008 0.013 0.256 0.016 0.004 0.034 1.726 1 0.343 0.364 0.063 0.25 1 0 1 0 1 -1 0 0 0;-.774 0.486 1.397 0.378 -.036 -.001 0.244 0.016 0.004 0.034 1.726 1 0.353 0.354 0.063 0.25 1 0 0 1 0 0 1 0 1;-.727 0.506 1.379 0.376 -.04 -.221 0.245 0.003 0.158 0.054 1.724 1 0.36 0.347 0.093 0.25 1 0 0 1 0 0 1 0 1;-.683 0.516 1.361 0.374 -.047 -.248 0.245 -.003 0.167 0.076 1.721 1 0.363 0.344 0.093 0.25 0 0 0 1 0 0 1 0 1;-.626 0.521 1.348 0.369 -.053 -.286 0.248 -.009 0.178 0.098 1.716 1 0.366 0.341 0.093 0.25 0 0 0 1 0 0 1 0 1;-.551 0.513 1.342 0.359 -.057 -.328 0.252 -.015 0.185 0.123 1.71 1 0.368 0.338 0.093 0.25 0 0 0 1 0 1 1 0 1;-.459 0.472 1.35 0.343 -.051 -.376 0.259 -.026 0.187 0.15 1.703 0.997 0.37 0.336 0.093 0.25 0 1 0 1 1 0 0 0 0;-.348 0.418 1.359 0.319 -.041 -.396 0.268 -.039 0.161 0.176 1.694 0.989 0.373 0.333 0.093 0.25 0 1 0 1 1 0 0 0 0;-.218 0.374 1.358 0.288 -.037 -.417 0.275 -.052 0.13 0.201 1.684 0.975 0.379 0.325 0.093 0.25 0 1 0 1 1 0 0 0 0;-.07 0.335 1.346 0.249 -.035 -.44 0.281 -.066 0.095 0.224 1.672 0.953 0.386 0.315 0.093 0.25 0 1 0 1 1 0 0 0 0;0.093 0.296 1.315 0.202 -.035 -.462 0.282 -.081 0.056 0.246 1.659 0.92 0.394 0.3 0.093 0.25 0 1 0 1 1 0 0 0 0;0.266 0.252 1.262 0.147 -.035 -.482 0.277 -.097 0.014 0.267 1.644 0.875 0.4 0.282 0.093 0.25 0 1 0 1 1 0 0 0 0;0.443 0.199 1.182 0.082 -.034 -.496 0.264 -.114 -.031 0.286 1.628 0.814 0.402 0.261 0.093 0.25 0 1 0 1 1 0 0 0 0;0.614 0.143 1.07 -.002 -.033 -.501 0.251 -.131 -.075 0.304 1.611 0.738 0.397 0.235 0.092 0.25 0 1 0 1 0 -1 0 1 0;0.765 0.117 0.924 -.101 -.043 -.491 0.237 -.149 -.115 0.322 1.592 0.661 0.381 0.205 0.089 0.25 0 1 0 0 0 -1 0 1 0;0.873 0.108 0.767 -.193 -.064 -.467 0.219 -.17 -.142 0.34 1.571 0.597 0.357 0.166 0.086 0.25 0 1 0 0 0 -1 0 1 0;0.944 0.106 0.609 -.276 -.091 -.43 0.198 -.195 -.156 0.358 1.55 0.548 0.327 0.118 0.083 0.25 0 1 0 -1 0 -1 0 1 0;0.981 0.097 0.46 -.35 -.117 -.384 0.177 -.221 -.158 0.377 1.527 0.51 0.293 0.062 0.081 0.25 0 1 0 -1 0 0 0 1 0;0.991 0.067 0.329 -.414 -.129 -.335 0.158 -.242 -.156 0.395 1.502 0.473 0.259 0.012 0.078 0.25 0 1 0 -1 0 0 0 1 0;0.978 0.024 0.221 -.469 -.13 -.289 0.141 -.26 -.152 0.415 1.476 0.441 0.227 -.03 0.075 0.25 0 1 0 -1 0 0 0 1 0;0.949 -.023 0.135 -.517 -.123 -.246 0.126 -.273 -.146 0.434 1.449 0.415 0.198 -.065 0.072 0.25 0 1 0 -1 -1 0 0 1 0;0.907 -.065 0.071 -.556 -.115 -.211 0.116 -.283 -.14 0.455 1.42 0.396 0.175 -.093 0.07 0.25 0 1 0 -1 -1 0 0 1 0;0.858 -.1 0.026 -.59 -.106 -.183 0.11 -.289 -.134 0.475 1.389 0.386 0.158 -.114 0.067 0.25 0 1 0 -1 -1 0 0 1 0;0.806 -.126 -.004 -.62 -.1 -.164 0.11 -.293 -.128 0.497 1.358 0.384 0.149 -.13 0.064 0.25 0 1 0 -1 -1 0 0 1 0;0.751 -.143 -.019 -.646 -.1 -.152 0.114 -.295 -.12 0.518 1.325 0.393 0.147 -.145 0.061 0.25 0 1 0 -1 -1 -1 0 1 0;0.696 -.154 -.017 -.668 -.11 -.147 0.123 -.3 -.102 0.541 1.29 0.426 0.152 -.172 0.058 0.25 0 1 0 -1 -1 -1 0 1 0;0.641 -.159 -.001 -.688 -.131 -.146 0.136 -.304 -.072 0.563 1.254 0.476 0.166 -.209 0.056 0.25 0 1 0 -1 -1 -1 0 1 0;0.585 -.158 0.024 -.704 -.163 -.146 0.152 -.305 -.034 0.587 1.217 0.534 0.185 -.251 0.053 0.25 0 1 0 0 -1 -1 0 1 0;0.529 -.152 0.048 -.717 -.203 -.141 0.17 -.3 0.005 0.61 1.178 0.58 0.207 -.288 0.05 0.25 0 1 0 0 -1 1 0 1 0;0.474 -.145 0.062 -.728 -.244 -.135 0.19 -.29 0.03 0.634 1.138 0.606 0.23 -.304 0.047 0.25 0 1 0 1 -1 -1 0 1 0;0.419 -.138 0.072 -.737 -.294 -.111 0.213 -.275 0.058 0.659 1.097 0.612 0.251 -.321 0.045 0.25 0 1 0 1 -1 -1 0 1 0;0.365 -.132 0.079 -.741 -.349 -.068 0.238 -.254 0.083 0.684 1.054 0.593 0.273 -.332 0.042 0.25 0 1 0 1 -1 1 0 1 0;0.314 -.133 0.08 -.739 -.404 -.022 0.266 -.232 0.092 0.709 1.009 0.558 0.293 -.327 0.039 0.25 0 1 0 1 -1 -1 0 1 0;0.266 -.137 0.086 -.727 -.461 0.048 0.296 -.202 0.1 0.735 0.964 0.496 0.313 -.321 0.036 0.25 0 1 0 1 -1 -1 0 1 0;0.287 -.162 0.075 0.391 -1.134 0.004 0.057 0.03 0.272 0.757 0.943 0.357 0.327 -.299 0.033 0 0 1 0 1 -1 1 1 1 0;0.345 -.231 0.014 0.444 -1.104 -.045 0.118 0.039 0.25 0.778 0.93 0.18 0.292 -.279 0.031 0 0 1 0 -1 -1 -1 1 1 0;0.397 -.302 -.035 0.473 -1.08 -.059 0.163 0.053 0.223 0.8 0.916 0.021 0.253 -.275 0.028 0 0 1 0 -1 -1 -1 1 1 0;0.452 -.367 -.072 0.513 -1.05 -.038 0.199 0.076 0.191 0.822 0.9 -.144 0.215 -.283 0.025 0 0 1 0 -1 -1 -1 1 1 0;0.516 -.426 -.091 0.563 -1.011 0.008 0.225 0.104 0.156 0.844 0.883 -.308 0.184 -.303 0.022 0 0 1 0 -1 -1 -1 1 1 0;0.597 -.467 -.096 0.714 -.827 -.015 0.173 0.034 0.182 0.852 0.865 -.463 0.161 -.33 0.02 0 0 1 0 -1 -1 -1 1 1 0;0.691 -.49 -.093 0.77 -.743 0.004 0.188 0.05 0.178 0.853 0.845 -.6 0.149 -.359 0.017 0 0 1 0 -1 -1 0 1 1 0]]
local clips = {}
for line in DATA:gmatch("[^\n]+") do
	local frames = {}
	for chunk in line:gmatch("[^;]+") do
		local f, a = {}, {}
		for v in chunk:gmatch("%S+") do
			if #f < 17 then table.insert(f, tonumber(v)) else table.insert(a, tonumber(v)) end
		end
		table.insert(frames, {f = f, a = a})
	end
	table.insert(clips, frames)
end
return clips

end
MODULES['student'] = function(...)

-- Student: DeadCar + the lessons. Situation close to a lesson = it replays what worked.
return function(Base, Lessons, name)
	local Student = {Name = name or "Student", tickSkip = 4, limit = 0.6}
	local playing, cooldown = nil, 0

	function Student.reset()
		playing, cooldown = nil, 0
		if Base.reset then Base.reset() end
	end

	function Student.resetPads() if Base.resetPads then Base.resetPads() end end

	local function result(a, source)
		return {action = a, index = 1, confidence = 1, entities = 0, source = source}
	end

	function Student.decide(w, prev, invert, beta, pause)
		local tick = w.tick or 0
		if cooldown > tick + 120 then cooldown = 0 end
		local f = not w.car.isDemoed and Lessons.features(w, invert)
		if (Base.busy and Base.busy()) or (Base.urgent and Base.urgent(w, invert)) then
			playing, f = nil, false
		end

		if playing then
			local i = playing.first + (tick - playing.tick) // 4
			local frame = playing.clip[i]
			local same = f and i >= playing.first and frame
			-- allow more drift once the move has started (jump, flip)
			if same and (frame.f[#frame.f] ~= f[#f] or Lessons.distance(f, frame.f) < Student.limit * 2) then
				Student.tickSkip = 4
				return result(frame.a, "lesson")
			end
			playing, cooldown = nil, tick + 30
		end

		if f and tick >= cooldown then
			local best, clip, first = Student.limit, nil, nil
			for c, frames in Lessons.all() do
				for i = 1, #frames - 3 do
					local d = Lessons.distance(f, frames[i].f, best)
					if d < best then best, clip, first = d, frames, i end
				end
				if pause and c % 8 == 0 then pause() end
			end
			if clip then
				playing = {clip = clip, first = first, tick = tick}
				Student.tickSkip = 4
				return result(clip[first].a, "lesson")
			end
		end

		local res = Base.decide(w, prev, invert, beta, pause)
		Student.tickSkip = Base.tickSkip or 8
		res.source = Base.Name .. " " .. (res.source or "")
		return res
	end

	return Student
end

end
MODULES['recorder'] = function(...)

-- Records the opponent's car (state + controls if the game exposes them) into workspace/Nightline/recordings.
return function(Common)
	local Http = game:GetService("HttpService")
	local DIR = "Nightline/recordings"
	local STEP, CHUNK = 4, 900 -- 30 frames/s, one file every 30 s

	local R = {on = false, frames = {}, total = 0, files = 0, lastTick = nil, session = 0, lastError = nil}

	local function r(x) return math.floor(x * 1000 + 0.5) / 1000 end
	local function v(a) return {r(a.X), r(a.Y), r(a.Z)} end

	local function carData(car)
		local b = car.body
		local d = {pos = v(b.pos), vel = v(b.vel), ang = v(b.angVel), fwd = v(b.fwd), up = v(b.up), right = v(b.right),
			boost = car.boost or 0, ground = car.isOnGround and true or false, jumped = car.hasJumped and true or false,
			double = car.hasDoubleJumped and true or false, flipped = car.hasFlipped and true or false,
			boosting = car.isBoosting and true or false, demoed = car.isDemoed and true or false}
		local c = car.controls
		if c then
			d.controls = {c.throttle or 0, c.steer or 0, c.pitch or 0, c.yaw or 0, c.roll or 0,
				c.jump and 1 or 0, c.boost and 1 or 0, c.handbrake and 1 or 0}
		end
		return d
	end

	function R.flush()
		if #R.frames == 0 then return end
		if not isfolder(DIR) then makefolder(DIR) end
		local file = ("%s/opp_%d_%03d.json"):format(DIR, R.session, R.files + 1)
		local ok, err = pcall(function()
			writefile(file, Http:JSONEncode({format = 1, hz = 120 / STEP, placeVersion = game.PlaceVersion, frames = R.frames}))
		end)
		if ok then R.files += 1 else R.lastError = tostring(err) end
		table.clear(R.frames)
	end

	function R.start()
		R.on, R.session, R.files, R.total, R.lastTick, R.lastError = true, os.time(), 0, 0, nil, nil
		table.clear(R.frames)
	end

	function R.stop()
		if not R.on then return end
		R.on = false
		R.flush()
	end

	function R.sample(w)
		if not R.on or not w then return end
		local tick = w.tick
		if not tick then return end
		if R.lastTick then
			if tick < R.lastTick then R.flush()
			elseif tick - R.lastTick < STEP then return end
		end
		local opps = Common.opponents(w)
		if #opps == 0 or not w.car or not w.ball then return end
		R.lastTick = tick
		local list = {}
		for _, o in opps do
			local d = carData(o.car)
			d.id = o.id
			table.insert(list, d)
		end
		local ball = w.ball.body
		table.insert(R.frames, {tick = tick, team = w.isMatch and w.team or 0,
			ball = {pos = v(ball.pos), vel = v(ball.vel), ang = v(ball.angVel)},
			me = carData(w.car), opponents = list})
		R.total += 1
		if #R.frames >= CHUNK then R.flush() end
	end

	return R
end

end
return (function(...)

local MODULES = ... or getgenv().NightlineModules
local VERSION = "1.7"
local SITE = getgenv().NightlineSite or "https://etherealhub.cc"
local DEV = getgenv().NightlineDev
local Http = game:GetService("HttpService")
local RunService = game:GetService("RunService")
local Players = game:GetService("Players")
local RS = game:GetService("ReplicatedStorage")
local LP = Players.LocalPlayer

if getgenv().NightlineResearch then pcall(getgenv().NightlineResearch.unload) end
local App = {}
getgenv().NightlineResearch = App

local function folder(p) if not isfolder(p) then makefolder(p) end end
folder("Nightline") folder("Nightline/research") folder("Nightline/cache")

local function module(name)
	if MODULES and MODULES[name] then return MODULES[name] end
	return assert(loadstring(readfile("Nightline/src/" .. name .. ".lua"), "@" .. name))
end

local RIPPLE_URL = "https://raw.githubusercontent.com/milkagamestudio-png/Turbo-soccer/refs/heads/main/ripple-v1.txt"
local SCRIPT_URL = ""
local function weights(name)
	if DEV then return readfile("Nightline/build/" .. name .. "_weights.txt") end
	local path = "Nightline/cache/" .. name .. "-v1.txt"
	if isfile(path) then return readfile(path) end
	if name == "ripple" then
		assert(RIPPLE_URL ~= "", "Ripple: put ripple-v1.txt in workspace/Nightline/cache/ or set RIPPLE_URL at the top of the script")
		local data = game:HttpGet(RIPPLE_URL)
		assert(#data > 1000000, "Ripple: download failed, check RIPPLE_URL")
		writefile(path, data)
		return data
	end

	local data = game:HttpGet(SITE .. "/research/turbo-soccer/" .. name .. "-v1.txt")
	assert(#data > 100000, "Could not download the " .. name .. " weights")
	writefile(path, data)
	return data
end

local Library
do

	local src = game:HttpGet(MILKA_LIB_URL)
	if setthreadidentity then pcall(setthreadidentity, 8) end
	Library = assert(loadstring(src, "@Milka"))()
end
local Options, Toggles = Library.Options, Library.Toggles
local function say(t) Library:Notify({Title = "Milka", Description = t, Time = 5}) end

local Nexto = module("nexto")()
local Turbo = module("turbo")()
local okBP, BallPrediction = pcall(function() return require(RS.Shared.Sim.BallPrediction) end)
local ballPredViz = okBP and select(2, pcall(BallPrediction.new)) or nil
local ballPredAI = okBP and select(2, pcall(BallPrediction.new)) or nil
local okU, Units = pcall(function() return require(LP.PlayerScripts.Client.Units) end)
local okM, Motion = pcall(function() return require(LP.PlayerScripts.Client.Motion) end)
local vizPath = {}

local function buildLive(w)
	if w.isMatch then
		local m = w.match
		local cars = {}
		for _, e in m.cars do
			if not e.vacant then table.insert(cars, e) end
		end
		local pl = m.pads
		local idx = w.prediction.localIndex
		return {cars = cars, ball = m.ball, pads = pl and (pl.pads or pl) or {}, tick = m.tick, me = idx and m.cars[idx]}
	end
	local me = {car = w.car, team = 0, index = 1}
	return {cars = {me}, ball = w.ball, pads = w.pads and w.pads.pads or {}, tick = w.tick, me = me}
end

local function predictViz(live, seconds)
	table.clear(vizPath)
	if not ballPredViz then return end
	ballPredViz:run(live.ball, seconds, 4)
	for i = 2, #ballPredViz.points do
		table.insert(vizPath, {pos = ballPredViz.points[i], t = ballPredViz.times[i]})
	end
end

local function pathFor(live)
	local out = {}
	if not ballPredAI then return out end
	ballPredAI:run(live.ball, 5, 4)
	for i = 2, #ballPredAI.points do
		out[#out + 1] = {pos = ballPredAI.points[i], t = ballPredAI.times[i]}
	end
	return out
end

local Ripple
local Common = module("common")()
local Lessons = module("lessons")()
local Builtin = module("builtin")()
Lessons.builtin = Builtin
local Recorder = module("recorder")()(Common)
local BRAINS = {}
local BRAIN_NAMES = {"Milka", "Milka Beta", "DeadCar", "Student", "Mirror", "SSL", "Nexto", "Ripple"}
local function brain(name)
	if BRAINS[name] then return BRAINS[name] end
	if name == "Nexto" then
		say("Loading Nexto (first time downloads 2.4 MB)...")
		Nexto.load(weights("nexto"))
		BRAINS.Nexto = Nexto
	elseif name == "Ripple" then
		say("Loading Ripple (first time downloads 5.6 MB)...")
		Ripple = Ripple or module("ripple")()(Nexto)
		Ripple.load(weights("ripple"))
		Ripple.pathProvider = pathFor
		Ripple.trackActions = Toggles.RippleMemory.Value
		BRAINS.Ripple = Ripple
	elseif name == "DeadCar" then
		BRAINS.DeadCar = module("deadcar9")()(Nexto) -- the v9 pilot, unchanged
	elseif name == "Milka" then
		brain("Nexto")
		BRAINS.Milka = module("deadcar")()(Nexto)
	elseif name == "Milka Beta" then
		brain("Nexto")
		-- Milka + the built-in lessons only
		local fixed = setmetatable({clips = Builtin}, {__index = Lessons})
		fixed.all = function() return Lessons.expand(Builtin) end
		local pilot = module("deadcar")()(Nexto)
		pilot.pro = true
		local beta = module("student")()(pilot, fixed, "Milka Beta")
		beta.limit = Options.StudentLimit.Value / 100
		BRAINS["Milka Beta"] = beta
	elseif name == "Student" then
		brain("Nexto")
		BRAINS.Student = module("student")()(module("deadcar")()(Nexto), Lessons)
		BRAINS.Student.limit = Options.StudentLimit.Value / 100
	elseif name == "Mirror" then
		BRAINS.Mirror = module("mirror")()(Common)
	elseif name == "SSL" then
		brain("Nexto")
		local SSL = module("ssl")()(Nexto)
		SSL.flick, SSL.flipReset, SSL.dribble = Toggles.SSLFlick.Value, Toggles.SSLReset.Value, Toggles.SSLDribble.Value
		BRAINS.SSL = SSL
	else
		error("unknown AI: " .. tostring(name))
	end
	return BRAINS[name]
end

-- "lessons with any AI": replays a matching lesson, otherwise the chosen AI plays
local function withLessons(b)
	if not (Toggles.LessonsAll and Toggles.LessonsAll.Value) or b == BRAINS.Student or b == BRAINS["Milka Beta"] then return b end
	local wrapped = module("student")()(b, Lessons, b.Name)
	wrapped.limit = Options.StudentLimit.Value / 100
	return wrapped
end

local D = Turbo.driver({})
App.driver = D
local Assist = module("assist")()

local viewport = workspace.CurrentCamera.ViewportSize
local width, height = math.min(780, viewport.X - 40), math.min(520, viewport.Y - 60)
local Window = Library:CreateWindow({Title = "Milka", Footer = "Turbo Soccer | v" .. VERSION .. " | RightShift to hide",
	Center = true, AutoShow = true, Resizable = true, Size = UDim2.fromOffset(width, height), NotifySide = "Right", ShowCustomCursor = false})
local Tabs = {
	Drive = Window:AddTab("Drive", "zap"),
	Research = Window:AddTab("Research", "flask-conical"),
}

local drive = Tabs.Drive:AddGroupbox({Name = "AI driver", Side = "Left"})
drive:AddLabel("Pick an AI and let it drive in a supported physics world.", true)
local driveToggle = drive:AddToggle("AIDrive", {Text = "Let the AI drive", Default = false})
drive:AddLabel("Shortcut"):AddKeyPicker("AIDriveKey", {Default = "F", Mode = "Toggle", SyncToggleState = true, Text = "Let the AI drive"})
drive:AddDropdown("Brain", {Text = "AI", Values = BRAIN_NAMES, Default = "Milka", Multi = false,
	Tooltip = "Milka: Nexto on the ground plus an aerial pilot. Milka Beta and Student add lessons. Nexto and Ripple: Rocket League bots."})
drive:AddSlider("Randomness", {Text = "Randomness", Default = 0, Min = 0, Max = 90, Rounding = 0, Suffix = "%",
	Tooltip = "0% always picks the action the AI likes best, like in its matches. Higher adds variety."})
drive:AddDropdown("Side", {Text = "Attack", Values = {"Orange goal (normal)", "Blue goal"}, Default = "Orange goal (normal)", Multi = false})
drive:AddToggle("RippleBot", {Text = "Ripple v1.1 (neural bot)", Default = false,
	Tooltip = "Selects Ripple and turns the AI on. Ripple v1.1 by Rolv-Arild (Ripple-RLBot), CC BY-NC-SA 4.0."}):AddKeyPicker("RippleBotKey", {Default = "N", SyncToggleState = true, Mode = "Toggle", Text = "Ripple"})
local statusLabel = drive:AddLabel("Off", true)

local think = Tabs.Drive:AddGroupbox({Name = "What it is thinking", Side = "Right"})
local actionLabel = think:AddLabel("Action: -", true)
local confLabel = think:AddLabel("Sure of it: -", true)
local lookLabel = think:AddLabel("Looking at: -", true)
think:AddToggle("ShowLines", {Text = "Show what it looks at", Default = true,
	Tooltip = "Draws lines from your car to the three things the AI pays most attention to."})
think:AddLabel("Nexto uses attention: before every decision they score each object on the field (you, the ball, all 34 boost pads) and mostly look at the top few.", true)

local perf = Tabs.Drive:AddGroupbox({Name = "Speed", Side = "Right"})
perf:AddSlider("Budget", {Text = "Work per frame", Default = 8, Min = 2, Max = 40, Rounding = 0, Suffix = " ms",
	Tooltip = "The least work done per frame. Each Nexto decision is about 13 ms of Luau. It is split across frames so the game stays smooth."})
perf:AddToggle("AutoBudget", {Text = "On-time reactions", Default = true,
	Tooltip = "Spends more of each frame when needed so every decision is ready within 1/15 s, the reaction time the AIs were trained with. Late decisions are why they get faked and miss aerials. Costs some FPS on slow PCs."})
perf:AddToggle("Kickoffs", {Text = "Nexto speed-flip kickoffs (matches)", Default = true,
	Tooltip = "Nexto's own scripted kickoff from its RLBot version."})
perf:AddToggle("Lockstep", {Text = "Wait for the AI (slow motion)", Default = true,
	Tooltip = "The game pauses until each decision is ready, so the AI plays exactly as it was trained."})
perf:AddToggle("MilkaDefense", {Text = "Milka: defense", Default = true,
	Tooltip = "Saves shots going into your goal. Also used by Milka Beta and Student."})
perf:AddToggle("MilkaBoost", {Text = "Milka: boost pickup", Default = true,
	Tooltip = "Takes a pad on the way when low on boost and the ball is far."})
perf:AddToggle("MilkaAerials", {Text = "Milka: more aerials", Default = true,
	Tooltip = "Also takes off based on where the ball will be, from 30 boost."})
perf:AddToggle("RippleMemory", {Text = "Ripple: remember its last actions", Default = true,
	Tooltip = "Ripple's input includes its last 6 actions. Off feeds it zeros instead (what the original Catware port did)."})
perf:AddToggle("SSLFlick", {Text = "SSL: flick", Default = true})
perf:AddToggle("SSLReset", {Text = "SSL: flip reset", Default = true})
perf:AddToggle("SSLDribble", {Text = "SSL: air dribble", Default = true})
local perfLabel = perf:AddLabel("-", true)

local assist = Tabs.Drive:AddGroupbox({Name = "Assists", Side = "Left"})
assist:AddLabel("Used when you drive yourself.", true)
assist:AddToggle("AutoFlip", {Text = "Auto flip into ball", Default = false, Tooltip = "Front/diagonal dodge when the ball is about to reach you"})
assist:AddSlider("FlipRange", {Text = "Flip range (uu)", Default = 240, Min = 150, Max = 450, Rounding = 0})
assist:AddToggle("AutoRecover", {Text = "Auto air recovery", Default = false, Tooltip = "Lands you on wheels when you're not touching air controls"})

local vis = Tabs.Drive:AddGroupbox({Name = "Visuals", Side = "Left"})
vis:AddToggle("BallPath", {Text = "Ball prediction path", Default = true})
vis:AddColorPicker("PathColor", {Text = "Path color", Default = Color3.fromRGB(255, 220, 60)})
vis:AddSlider("PathSeconds", {Text = "Prediction seconds", Default = 2, Min = 1, Max = 6, Rounding = 1})
vis:AddToggle("BoostESP", {Text = "Boost amount over cars", Default = true})

local AUTOLOAD_FLAG = "Nightline/autoload"
local menu = Tabs.Drive:AddGroupbox({Name = "Menu", Side = "Right"})
menu:AddToggle("AutoLoad", {Text = "Auto-load after teleport", Default = isfile(AUTOLOAD_FLAG),
	Tooltip = "Re-runs this script when you teleport to another Turbo Soccer server. Needs SCRIPT_URL at the top of the script."})

local run = Tabs.Research:AddGroupbox({Name = "This run", Side = "Left"})
local runLabel = run:AddLabel("No data yet. Turn the AI on.", true)
run:AddButton({Text = "Start a new run", Func = function() D.resetStats() say("Stats cleared") end})
local function saveRun(tag)
	local s = D.summary()
	if not s then say("Nothing to save yet") return end
	s.events = D.stats.events
	s.version, s.placeVersion, s.savedAt = VERSION, game.PlaceVersion, os.time()
	local fname = ("Nightline/research/%s_%s_%d.json"):format(tag or "run", s.brain:gsub("%W", ""), os.time())
	writefile(fname, Http:JSONEncode(s))
	return fname
end
run:AddButton({Text = "Save run to file", Func = function() local n = saveRun() if n then say("Saved " .. n) end end})
run:AddButton({Text = "Copy summary", Func = function()
	local s = D.summary()
	if s and setclipboard then s.events = nil setclipboard(Http:JSONEncode(s)) say("Copied") end
end})

local bench = Tabs.Research:AddGroupbox({Name = "Benchmark", Side = "Right"})
bench:AddLabel("Lets each AI drive for the same time, one after another, and saves a report you can compare.", true)
bench:AddSlider("BenchSecs", {Text = "Time per AI", Default = 120, Min = 30, Max = 600, Rounding = 0, Suffix = " s"})
local benchLabel = bench:AddLabel("Not running", true)
local benching = false
bench:AddButton({Text = "Run benchmark", Primary = true, Func = function()
	if benching then benching = false return end
	benching = true
	task.spawn(function()
		local report, keep = {}, Options.Brain.Value
		for _, name in BRAIN_NAMES do
			if not benching then break end
			Options.Brain:SetValue(name)
			D.resetStats()
			Toggles.AIDrive:SetValue(true)
			local secs = Options.BenchSecs.Value
			while benching and D.stats.ticks < secs * 120 do
				if not D.on then benching = false break end
				benchLabel:SetText(("%s: %d / %d s"):format(name, D.stats.ticks // 120, secs))
				task.wait(0.5)
			end
			local s = D.summary()
			if s then s.events = D.stats.events table.insert(report, s) end
			Toggles.AIDrive:SetValue(false)
			task.wait(1)
		end
		Options.Brain:SetValue(keep)
		if #report > 0 then
			local file = ("Nightline/research/benchmark_%d.json"):format(os.time())
			writefile(file, Http:JSONEncode({version = VERSION, placeVersion = game.PlaceVersion, trials = report}))
			local out = {}
			for _, s in report do table.insert(out, ("%s: %d goals, %d shots, %d touches"):format(s.brain, s.goals, s.shots, s.touches)) end
			benchLabel:SetText(table.concat(out, "\n") .. "\nSaved " .. file)
			say("Benchmark done")
		else
			benchLabel:SetText("Stopped")
		end
		benching = false
	end)
end})

local assistOpts = {autoFlip = false, flipRange = 240, autoRecover = false}
local function assistDrive(ctrl, w)
	if not w.isMatch and okM and Motion.atMenu and Motion.atMenu() then return end
	local live = buildLive(w)
	if live and live.me then Assist.drive(ctrl, live, assistOpts) end
end

local function applyOptions()
	D.beta = 1 - (Options.Randomness.Value / 100)
	D.offlineInvert = Options.Side.Value == "Blue goal"
	if not D.matchMode then D.invert = D.offlineInvert end
	D.budget = Options.Budget.Value / 1000
	D.lockstep = Toggles.Lockstep.Value
	D.autoBudget = Toggles.AutoBudget.Value
	D.kickoffs = Toggles.Kickoffs.Value
	Nexto.tuning = {defense = Toggles.MilkaDefense.Value, boost = Toggles.MilkaBoost.Value, aerials = Toggles.MilkaAerials.Value}
	if BRAINS.SSL then BRAINS.SSL.flick, BRAINS.SSL.flipReset, BRAINS.SSL.dribble = Toggles.SSLFlick.Value, Toggles.SSLReset.Value, Toggles.SSLDribble.Value end
	if BRAINS.Ripple then BRAINS.Ripple.trackActions = Toggles.RippleMemory.Value end
	assistOpts.autoFlip, assistOpts.flipRange, assistOpts.autoRecover = Toggles.AutoFlip.Value, Options.FlipRange.Value, Toggles.AutoRecover.Value
	D.assist = (assistOpts.autoFlip or assistOpts.autoRecover) and assistDrive or nil
	D.assistWanted = assistOpts.autoFlip or assistOpts.autoRecover or Toggles.BallPath.Value or Toggles.BoostESP.Value or App.extraWanted
	if D.assistWanted and not D.world() then task.spawn(function() pcall(D.attach) end) end
end
for _, k in {"Lockstep", "AutoBudget", "Kickoffs", "MilkaDefense", "MilkaBoost", "MilkaAerials", "RippleMemory", "AutoFlip", "AutoRecover", "BallPath", "BoostESP", "SSLFlick", "SSLReset", "SSLDribble"} do Toggles[k]:OnChanged(applyOptions) end
for _, k in {"Randomness", "Side", "Budget", "FlipRange"} do Options[k]:OnChanged(applyOptions) end
applyOptions()

Options.Brain:OnChanged(function(v)
	local ok, b = pcall(brain, v)
	if not ok then say("Could not load " .. tostring(v) .. ": " .. tostring(b)) return end
	D.setBrain(withLessons(b))
	D.resetStats()
end)

Toggles.RippleBot:OnChanged(function(v)
	if v then
		Options.Brain:SetValue("Ripple")
		Toggles.AIDrive:SetValue(true)
	elseif Options.Brain.Value == "Ripple" then
		Toggles.AIDrive:SetValue(false)
	end
end)

driveToggle:OnChanged(function(v)
	if not v and Toggles.RippleBot.Value then Toggles.RippleBot:SetValue(false) end
	if not v then D.setOn(false) return end
	if not D.brain then
		local ok, b = pcall(brain, Options.Brain.Value)
		if not ok then say(tostring(b)) Toggles.AIDrive:SetValue(false) return end
		D.setBrain(withLessons(b))
	end
	local ok, why = D.setOn(true)
	if not ok then say(why) task.defer(function() Toggles.AIDrive:SetValue(false) end) end
end)

-- ===== Record tab and Trainer mode =====
do
	local UIS = game:GetService("UserInputService")
	local tab = Window:AddTab("Record", "video")

	local rec = tab:AddGroupbox({Name = "Opponent car", Side = "Left"})
	rec:AddLabel("Records its movements into workspace/Nightline/recordings.", true)
	rec:AddToggle("RecordOpp", {Text = "Record opponent", Default = false})
	local recLabel = rec:AddLabel("Stopped", true)

	local train = tab:AddGroupbox({Name = "Trainer", Side = "Right"})
	train:AddLabel("Shows an in-game SAVE ACTION button (G key). Saved actions are used by the Student bot.", true)
	train:AddToggle("Trainer", {Text = "Trainer mode", Default = false})
	train:AddSlider("LessonSeconds", {Text = "Saved length", Default = 3, Min = 1, Max = 8, Rounding = 1, Suffix = " s"})
	train:AddSlider("StudentLimit", {Text = "Student: tolerance", Default = 60, Min = 20, Max = 150, Rounding = 0,
		Tooltip = "Low = it only replays a lesson in a very similar situation. High = more often, but less relevant."})
	train:AddToggle("LessonsAll", {Text = "Use lessons with any AI", Default = false,
		Tooltip = "The selected AI replays your lessons when the situation matches, and plays normally the rest of the time."})
	local lessonLabel = train:AddLabel("-", true)

	local ok, err = pcall(Lessons.load)
	if not ok then warn("[Milka] lessons: " .. tostring(err)) end
	train:AddDropdown("LessonPick", {Text = "Saved lessons", Values = {"-"}, Default = "-", Multi = false})
	local function showCount()
		local items, per, parts = {}, {}, {}
		for i, l in Lessons.saved do
			local who = tostring(l.bot or "?")
			per[who] = (per[who] or 0) + 1
			table.insert(items, ("%d. %s, %.1f s"):format(i, who, #l.frames / 30))
		end
		for who, n in per do table.insert(parts, ("%s %d"):format(who, n)) end
		lessonLabel:SetText(("Lessons in folder: %d (+%d built in)\n%s"):format(#Lessons.clips, #Builtin, table.concat(parts, ", ")))
		if #items == 0 then items = {"-"} end
		pcall(function()
			Options.LessonPick:SetValues(items)
			Options.LessonPick:SetValue(items[#items])
		end)
	end
	train:AddButton({Text = "Delete selected lesson", Func = function()
		local index = tonumber(tostring(Options.LessonPick.Value):match("^(%d+)%."))
		say(index and Lessons.remove(index) and "Lesson deleted" or "No lesson selected")
		showCount()
	end})
	showCount()

	local gui, button
	local function saveAction()
		if not Toggles.Trainer.Value then return end
		local who = (D.on and D.brain) and D.brain.Name or "joueur"
		local done, info = Lessons.save(who)
		say(done and ("Action saved (" .. who .. ")") or info)
		showCount()
		if button and done then
			button.Text = "SAVED!"
			task.delay(0.8, function() if button then button.Text = "SAVE ACTION (G)" end end)
		end
	end

	local function showButton(on)
		if gui then gui:Destroy() gui, button = nil, nil end
		if not on then return end
		gui = Instance.new("ScreenGui")
		gui.Name, gui.ResetOnSpawn, gui.DisplayOrder = "MilkaTrainer", false, 50
		button = Instance.new("TextButton")
		button.Size, button.Position = UDim2.fromOffset(190, 48), UDim2.new(1, -210, 0.62, 0)
		button.BackgroundColor3, button.TextColor3 = Color3.fromRGB(40, 170, 90), Color3.new(1, 1, 1)
		button.Font, button.TextSize, button.Text = Enum.Font.GothamBold, 18, "SAVE ACTION (G)"
		local corner = Instance.new("UICorner")
		corner.CornerRadius = UDim.new(0, 8)
		corner.Parent = button
		button.Parent = gui
		button.Activated:Connect(saveAction)
		local okParent = pcall(function() gui.Parent = (gethui and gethui()) or game:GetService("CoreGui") end)
		if not okParent then gui.Parent = LP.PlayerGui end
	end

	local keyConn = UIS.InputBegan:Connect(function(input)
		if input.KeyCode == Enum.KeyCode.G and not UIS:GetFocusedTextBox() then saveAction() end
	end)

	train:AddButton({Text = "Undo last lesson", Func = function()
		say(Lessons.undo() and "Last lesson deleted" or "No lesson")
		showCount()
	end})

	local function refresh()
		App.extraWanted = Toggles.RecordOpp.Value or Toggles.Trainer.Value
		D.tap = Toggles.Trainer.Value and function(c, w) Lessons.capture(c, w, D.invert) end or nil
		applyOptions()
	end
	Toggles.RecordOpp:OnChanged(function(on)
		if on then
			Recorder.start()
		else
			Recorder.stop()
			say(("Recording: %d frames, %d file(s)"):format(Recorder.total, Recorder.files))
			recLabel:SetText("Stopped")
		end
		refresh()
	end)
	Toggles.Trainer:OnChanged(function(on)
		table.clear(Lessons.buffer)
		Lessons.lastTick = nil
		showButton(on)
		refresh()
	end)
	Options.LessonSeconds:OnChanged(function() Lessons.seconds = Options.LessonSeconds.Value end)
	Options.StudentLimit:OnChanged(function()
		if BRAINS.Student then BRAINS.Student.limit = Options.StudentLimit.Value / 100 end
		if BRAINS["Milka Beta"] then BRAINS["Milka Beta"].limit = Options.StudentLimit.Value / 100 end
		if D.brain and D.brain.limit then D.brain.limit = Options.StudentLimit.Value / 100 end
	end)
	Toggles.LessonsAll:OnChanged(function()
		if not D.brain then return end
		local ok, b = pcall(brain, Options.Brain.Value)
		if ok then D.setBrain(withLessons(b)) end
	end)

	local shownAt = 0
	local recConn = RunService.Heartbeat:Connect(function()
		if not Recorder.on then return end
		local good, why = pcall(Recorder.sample, D.world())
		if not good then Recorder.lastError = tostring(why) end
		if os.clock() - shownAt > 0.5 then
			shownAt = os.clock()
			if Recorder.lastError then
				recLabel:SetText("Error: " .. Recorder.lastError)
			elseif Recorder.total == 0 then
				recLabel:SetText("Waiting for an opponent...")
			else
				recLabel:SetText(("%d frames, %d s, %d file(s) written"):format(Recorder.total, Recorder.total // 30, Recorder.files))
			end
		end
	end)

	App.stopRecordTab = function()
		pcall(Recorder.stop)
		recConn:Disconnect()
		keyConn:Disconnect()
		D.tap = nil
		showButton(false)
	end
end

local SAY = {[1] = "forward", [-1] = "reverse"}
local function describe(a, onGround)
	local parts = {}
	if a[7] > 0 then table.insert(parts, "boost") elseif SAY[a[1]] then table.insert(parts, SAY[a[1]]) end
	if onGround then
		if a[2] ~= 0 then table.insert(parts, a[2] > 0 and "turn right" or "turn left") end
	else
		if a[3] ~= 0 then table.insert(parts, a[3] > 0 and "nose down" or "nose up") end
		if a[4] ~= 0 then table.insert(parts, a[4] > 0 and "yaw right" or "yaw left") end
		if a[5] ~= 0 then table.insert(parts, a[5] > 0 and "roll right" or "roll left") end
	end
	if a[6] > 0 then table.insert(parts, onGround and "jump" or "flip / jump") end
	if a[8] > 0 then table.insert(parts, "powerslide") end
	return #parts > 0 and table.concat(parts, ", ") or "coast"
end

local lines = {}
local hasDrawing = typeof(Drawing) == "table" or type(Drawing) == "table"
if hasDrawing then
	for i = 1, 3 do
		local l = Drawing.new("Line")
		l.Thickness, l.Visible = 3 - (i - 1) * 0.8, false
		l.Color = Color3.fromRGB(255, 255, 255)
		l.Transparency = 1 - (i - 1) * 0.25
		lines[i] = l
	end
end

local function studs(v) return Vector3.new(v.X / 10, v.Z / 10, v.Y / 10) end
local function entityPos(w, name)
	if name == "you" then return w.car.body.pos end
	if name == "ball" then return w.ball.body.pos end
	if name == "opponent" or name == "teammate" then
		local list = w[name == "opponent" and "opponents" or "teammates"]
		local c = list and list[1]
		return c and c.body.pos
	end
	local i = tonumber(name:match("(%d+)$"))
	local p = i and w.pads.pads[i]
	return p and p.pos
end

local top = {}
local function topAttention(res)
	table.clear(top)
	if not (res and res.attn and res.names) then return top end
	for j, n in res.names do if n ~= "you" then table.insert(top, {n, res.attn[j]}) end end
	table.sort(top, function(a, b) return a[2] > b[2] end)
	return top
end

local renderConn = RunService.RenderStepped:Connect(function()
	local w, res = D.world(), D.last
	local show = hasDrawing and D.on and Toggles.ShowLines.Value and w and res and res.names
	local cam = workspace.CurrentCamera
	for i = 1, #lines do
		local l, t = lines[i], show and top[i]
		local p = t and entityPos(w, t[1])
		if p then
			local a, onA = cam:WorldToViewportPoint(studs(w.car.body.pos))
			local b, onB = cam:WorldToViewportPoint(studs(p))
			l.From, l.To, l.Visible = Vector2.new(a.X, a.Y), Vector2.new(b.X, b.Y), (onA or onB) and a.Z > 0 and b.Z > 0
		else
			l.Visible = false
		end
	end
end)

local vlines, vtexts = {}, {}
local overlayOffset = Vector2.new(0, 0) -- manual correction, set in the Other tab
local landing = hasDrawing and Drawing.new("Circle") or nil
if landing then landing.Thickness, landing.NumSides, landing.Filled = 2, 24, false end
local function worldToScreen(v)
	local pos = (okU and Units and Units.pos) and Units.pos(v) or studs(v)
	local s, on = workspace.CurrentCamera:WorldToViewportPoint(pos)
	return Vector2.new(s.X, s.Y) + overlayOffset, on and s.Z > 0
end
local function vline(i)
	local l = vlines[i]
	if not l then l = Drawing.new("Line") l.Thickness = 2 vlines[i] = l end
	return l
end
local function vtext(i)
	local t = vtexts[i]
	if not t then t = Drawing.new("Text") t.Size, t.Center, t.Outline = 16, true, true vtexts[i] = t end
	return t
end
local vframe = 0
local function visuals()
	if not hasDrawing then return end
	local w = D.world()
	local live = w and buildLive(w)
	if live and not w.isMatch and okM and Motion.atMenu and Motion.atMenu() then live = nil end
	if landing then landing.Visible = false end
	local n, m = 0, 0
	if live and live.ball then
		vframe = vframe + 1
		local wantPath = Toggles.BallPath.Value or Toggles.AutoFlip.Value
		if wantPath then
			if vframe % 2 == 0 or #vizPath == 0 then predictViz(live, Options.PathSeconds.Value) end
		else
			table.clear(vizPath)
		end
		Assist.path = vizPath
		if Toggles.BallPath.Value and #vizPath > 1 then
			local col = Options.PathColor.Value
			local prev, prevOn = worldToScreen(live.ball.body.pos)
			for _, pt in vizPath do
				local s, on = worldToScreen(pt.pos)
				if on and prevOn then
					n = n + 1
					local l = vline(n)
					l.From, l.To, l.Color, l.Visible = prev, s, col, true
				end
				prev, prevOn = s, on
			end
			if landing then
				for _, pt in vizPath do
					if pt.pos.z < 110 then
						local s, on = worldToScreen(pt.pos)
						if on then landing.Position, landing.Radius, landing.Color, landing.Visible = s, 12, col, true end
						break
					end
				end
			end
		end
		if Toggles.BoostESP.Value then
			local me = live.me
			for _, e in live.cars do
				if e ~= me and not e.car.isDemoed then
					local s, on = worldToScreen(e.car.body.pos + vector.create(0, 0, 90))
					if on then
						m = m + 1
						local t = vtext(m)
						t.Text = string.format("%d", math.floor(e.car.boost))
						t.Color = (me and e.team == me.team) and Color3.fromRGB(90, 170, 255) or Color3.fromRGB(255, 110, 60)
						t.Position, t.Visible = s, true
					end
				end
			end
		end
	end
	for i = n + 1, #vlines do vlines[i].Visible = false end
	for i = m + 1, #vtexts do vtexts[i].Visible = false end
end
local visConn = RunService.RenderStepped:Connect(function()
	local ok, err = pcall(visuals)
	if not ok then warn("[Milka] visuals: " .. tostring(err)) end
end)

local tpConn = LP.OnTeleport:Connect(function(state)
	if state == Enum.TeleportState.Started and Toggles.AutoLoad.Value and not App.queued and SCRIPT_URL ~= "" and queue_on_teleport then
		App.queued = true
		queue_on_teleport('if not game:IsLoaded() then game.Loaded:Wait() end loadstring(game:HttpGet("' .. SCRIPT_URL .. '"))()')
	end
end)
Toggles.AutoLoad:OnChanged(function(on)
	if on then
		if SCRIPT_URL == "" then
			say("Set SCRIPT_URL at the top of the script to use auto-load")
			task.defer(function() Toggles.AutoLoad:SetValue(false) end)
			return
		end
		folder("Nightline")
		writefile(AUTOLOAD_FLAG, "1")
	elseif isfile(AUTOLOAD_FLAG) then
		delfile(AUTOLOAD_FLAG)
	end
end)

D.onDecision = function() topAttention(D.last) end

local alive = true
task.spawn(function()
	while alive do
		task.wait(0.25)
		local res, w = D.last, D.world()
		if D.on then
			if D.waiting then
				statusLabel:SetText("On, waiting for the next match or Free Play")
			elseif D.matchMode then
				statusLabel:SetText(("Driving with %s | match, %s team"):format(D.brain.Name, D.invert and "orange" or "blue"))
			else
				statusLabel:SetText(("Driving with %s | mode: %s"):format(D.brain.Name, Turbo.mode()))
			end
		else
			local mode = Turbo.mode()
			statusLabel:SetText("Off | mode: " .. (mode ~= "" and mode or "-"))
		end
		if res and w then
			actionLabel:SetText("Action: " .. describe(res.action, w.car.isOnGround) .. (res.source and ("  [" .. res.source .. "]") or ""))
			confLabel:SetText(("Sure of it: %d%%"):format(math.floor((res.confidence or 0) * 100 + 0.5)))
			if #top > 0 then
				local parts = {}
				for i = 1, math.min(3, #top) do table.insert(parts, ("%s %d%%"):format(top[i][1], math.floor(top[i][2] * 100 + 0.5))) end
				lookLabel:SetText("Looking at: " .. table.concat(parts, ", "))
			else
				lookLabel:SetText("Looking at: (nothing to show for this AI)")
			end
		end
		local s = D.summary()
		if s then
			perfLabel:SetText(("%.0f ms per decision, %.1f decisions a second, reacts %.0f ms after it looks"):format(s.inferMsAvg, s.decisionsPerSec, s.latencyMsAvg))
			runLabel:SetText(("%s, %d s of play\nGoals: %d   Shots: %d   Touches: %d\nTouches a minute: %.1f\nAverage speed: %.0f   Average distance to ball: %.0f\nIn the air: %.0f%%   Boosting: %.0f%%   Supersonic: %.0f%%"):format(
				s.brain, s.seconds, s.goals, s.shots, s.touches, s.touchesPerMin, s.avgSpeed, s.avgBallDist, s.airPct, s.boostPct, s.supersonicPct))
		end
	end
end)

-- ===== Other tab: visuals and comfort features taken from Blashey's script =====
do
	local tab = Window:AddTab("Other", "tag")
	local vis = tab:AddGroupbox({Name = "Visuals", Side = "Left"})
	vis:AddToggle("BL_Pads", {Text = "Boost pad timers", Default = false})
	vis:AddToggle("BL_Line", {Text = "Line to the ball", Default = false})
	vis:AddToggle("BL_Hitbox", {Text = "Your car's hitbox", Default = false})
	vis:AddToggle("BL_Flip", {Text = "Flip indicator", Default = false})
	vis:AddToggle("BL_OppFlip", {Text = "Opponents' flip", Default = false})
	vis:AddToggle("BL_PadBox", {Text = "Boost pad hitboxes", Default = false})
	vis:AddToggle("BL_Goals", {Text = "Goal hitboxes", Default = false})
	vis:AddToggle("BL_Ball", {Text = "Ball ESP", Default = false})

	vis:AddSlider("BL_OffX", {Text = "Overlay offset X", Default = 0, Min = -400, Max = 400, Rounding = 0,
		Tooltip = "Moves the lines and texts if they are shifted on your screen. Positive = right."})
	vis:AddSlider("BL_OffY", {Text = "Overlay offset Y", Default = 0, Min = -400, Max = 400, Rounding = 0,
		Tooltip = "Positive = down."})
	local function applyOffset() overlayOffset = Vector2.new(Options.BL_OffX.Value, Options.BL_OffY.Value) end
	Options.BL_OffX:OnChanged(applyOffset)
	Options.BL_OffY:OnChanged(applyOffset)

	local comfort = tab:AddGroupbox({Name = "Comfort", Side = "Right"})
	comfort:AddToggle("BL_Skip", {Text = "Skip replays", Default = false})
	comfort:AddToggle("BL_AFK", {Text = "Anti-AFK (avoids the Roblox kick)", Default = false})

	local info = tab:AddGroupbox({Name = "Match info", Side = "Right"})
	local stateLabel = info:AddLabel("Waiting for a match...", true)
	local teamLabel = info:AddLabel("-", true)
	local rosterLabel = info:AddLabel("-", true)

	local shown = true
	local found
	local function world() return D.world() or found end

	-- find the match, with the same functions as the AI
	task.spawn(function()
		while shown do
			local ok, err = pcall(function()
				local p = Turbo.findPrediction()
				if p then
					found = Turbo.matchView(p)
				else
					found = Turbo.findWorld()
				end
			end)
			local w = world()
			if not ok then
				stateLabel:SetText("Error: " .. tostring(err))
			elseif not w then
				stateLabel:SetText("Waiting for a match...")
				teamLabel:SetText("-")
				rosterLabel:SetText("-")
			else
				pcall(function()
					local live = buildLive(w)
					local allies, opponents = 0, 0
					for _, e in live.cars do
						if e ~= live.me then
							if live.me and e.team == live.me.team then allies += 1 else opponents += 1 end
						end
					end
					stateLabel:SetText(w.isMatch and "Match detected" or "Practice detected")
					teamLabel:SetText("Your team: " .. ((live.me and live.me.team == 1) and "orange" or "blue"))
					rosterLabel:SetText(("%d teammate(s), %d opponent(s)"):format(allies, opponents))
				end)
			end
			task.wait(3)
		end
	end)

	-- skip replays
	task.spawn(function()
		while shown do
			task.wait(1)
			if Toggles.BL_Skip.Value then
				pcall(function()
					local list
					if type(filtergc) == "function" then
						list = filtergc("table", {Keys = {"skipVotes", "skipPrompt"}}, false)
					elseif type(getgc) == "function" then
						list = getgc(true)
					end
					for _, r in list or {} do
						if type(r) == "table" and rawget(r, "skipVotes") and rawget(r, "skipPrompt") and not rawget(r, "voted") then
							local event = RS:FindFirstChild("Match") and RS.Match:FindFirstChild("Event")
							if event then event:FireServer({kind = "skipReplay"}) end
							local get, set = getthreadidentity, setthreadidentity
							local old = get and get()
							if set and old then set(2) end
							if r.onSkip then pcall(r.onSkip) end
							if r.skip then pcall(r.skip, r) end
							if set and old then set(old) end
							break
						end
					end
				end)
			end
		end
	end)

	local afkConn = LP.Idled:Connect(function()
		if not Toggles.BL_AFK.Value then return end
		pcall(function()
			local vu = game:GetService("VirtualUser")
			vu:CaptureController()
			vu:ClickButton2(Vector2.new())
		end)
	end)

	-- drawings
	local pool = {Line = {}, Text = {}}
	local used = {Line = 0, Text = 0}
	local function draw(kind)
		used[kind] += 1
		local o = pool[kind][used[kind]]
		if not o then
			o = Drawing.new(kind)
			if kind == "Text" then o.Size, o.Center, o.Outline = 16, true, true else o.Thickness = 2 end
			pool[kind][used[kind]] = o
		end
		return o
	end
	local function line(a, b, color)
		local p, pOn = worldToScreen(a)
		local q, qOn = worldToScreen(b)
		if pOn and qOn then
			local l = draw("Line")
			l.From, l.To, l.Color, l.Visible = p, q, color, true
		end
	end
	local function label(pos, text, color)
		local s, on = worldToScreen(pos)
		if on then
			local t = draw("Text")
			t.Position, t.Text, t.Color, t.Visible = s, text, color, true
		end
	end
	-- 3D hitbox: rendered by Roblox in the world, so it cannot drift from the car on screen
	local hitPart
	local function toWorld(v) return (okU and Units and Units.pos) and Units.pos(v) or studs(v) end
	local function updateHitbox()
		local w = Toggles.BL_Hitbox.Value and world()
		local me = w and buildLive(w).me
		local car = me and me.car
		if not (car and car.halfExtents) then
			if hitPart then hitPart.Parent = nil end
			return
		end
		if not hitPart then
			hitPart = Instance.new("Part")
			hitPart.Name, hitPart.Anchored, hitPart.Transparency = "MilkaHitbox", true, 1
			hitPart.CanCollide, hitPart.CanQuery, hitPart.CanTouch, hitPart.CastShadow = false, false, false, false
			local outline = Instance.new("SelectionBox")
			outline.Color3, outline.LineThickness, outline.Adornee = Color3.fromRGB(0, 255, 160), 0.05, hitPart
			outline.Parent = hitPart
		end
		local b, h = car.body, car.halfExtents
		local o = car.hitboxOffset
		local c = o and (b.pos + b.fwd * o.X + b.up * o.Z) or b.pos
		local center = toWorld(c)
		local f = toWorld(c + b.fwd * h.X) - center
		local r = toWorld(c + b.fwd:Cross(b.up) * h.Y) - center
		local u = toWorld(c + b.up * h.Z) - center
		hitPart.Size = Vector3.new(r.Magnitude, u.Magnitude, f.Magnitude) * 2
		hitPart.CFrame = CFrame.lookAt(center, center + f, u.Unit)
		hitPart.Parent = workspace.CurrentCamera
	end

	-- everything below lives in the 3D world, so no screen offset
	local folder3d, objects = Instance.new("Folder"), {}
	folder3d.Name = "MilkaVisuals"

	local function anchor(key)
		local o = objects[key]
		if not o then
			local part = Instance.new("Part")
			part.Anchored, part.Transparency, part.Size = true, 1, Vector3.new(0.1, 0.1, 0.1)
			part.CanCollide, part.CanQuery, part.CanTouch, part.CastShadow = false, false, false, false
			part.Parent = folder3d
			o = {part = part}
			objects[key] = o
		end
		return o
	end
	local function billboard(o)
		if not o.gui then
			local gui = Instance.new("BillboardGui")
			gui.Size, gui.AlwaysOnTop, gui.Adornee = UDim2.fromOffset(90, 24), true, o.part
			local t = Instance.new("TextLabel")
			t.Size, t.BackgroundTransparency = UDim2.fromScale(1, 1), 1
			t.Font, t.TextSize, t.TextStrokeTransparency = Enum.Font.GothamBold, 16, 0
			t.Parent = gui
			gui.Parent = o.part
			o.gui, o.text = gui, t
		end
		return o.gui, o.text
	end
	local function adorn(o, class, color, transparency)
		if not o.shape then
			local a = Instance.new(class)
			a.Adornee, a.Color3, a.Transparency, a.AlwaysOnTop, a.ZIndex = o.part, color, transparency, true, 1
			a.Parent = o.part
			o.shape = a
		end
		return o.shape
	end

	local function updateVisuals()
		local w = world()
		if not w then folder3d.Parent = nil return end
		folder3d.Parent = workspace.CurrentCamera
		local live = buildLive(w)
		local origin = vector.create(0, 0, 0)
		local scale = (toWorld(vector.create(100, 0, 0)) - toWorld(origin)).Magnitude / 100 -- studs per unit
		local upward = (toWorld(vector.create(0, 0, 100)) - toWorld(origin)).Unit

		for i, p in live.pads do
			local showTime = Toggles.BL_Pads.Value and not p.isActive
			local t = objects["time" .. i]
			if showTime then
				t = anchor("time" .. i)
				t.part.Position = toWorld(p.pos) + upward * (220 * scale)
				local gui, text = billboard(t)
				local cd = tonumber(p.cooldown) or 0
				if cd > 11 then cd /= 120 end
				text.Text = cd > 0 and ("%.1fs"):format(cd) or "X"
				text.TextColor3 = p.isBig and Color3.fromRGB(255, 198, 46) or Color3.fromRGB(255, 120, 120)
				gui.Enabled = true
			elseif t and t.gui then
				t.gui.Enabled = false
			end

			local box = objects["pad" .. i]
			if Toggles.BL_PadBox.Value then
				box = anchor("pad" .. i)
				local height = 165 * scale
				local center = toWorld(p.pos)
				center += upward * (height / 2 - p.pos.Z * scale) -- sits on the ground
				box.part.CFrame = CFrame.lookAt(center, center + upward) -- cylinder axis = up
				local shape = adorn(box, "CylinderHandleAdornment",
					p.isBig and Color3.fromRGB(255, 198, 46) or Color3.fromRGB(0, 200, 255), 0.6)
				-- standard Rocket League pickup radii: 208 (big) and 144 (small)
				shape.Radius, shape.Height = (p.isBig and 208 or 144) * scale, height
				shape.InnerRadius = shape.Radius * 0.92
				shape.Visible = p.isActive and true or false
			elseif box and box.shape then
				box.shape.Visible = false
			end
		end

		for n, side in {1, -1} do
			local g = objects["goal" .. n]
			if Toggles.BL_Goals.Value then
				g = anchor("goal" .. n)
				local c = vector.create(0, side * (5124.25 + 440), 321.39)
				local center = toWorld(c)
				local x = (toWorld(c + vector.create(892.755, 0, 0)) - center).Magnitude
				local forward = toWorld(c + vector.create(0, 440, 0)) - center
				local z = (toWorld(c + vector.create(0, 0, 321.39)) - center).Magnitude
				g.part.Size = Vector3.new(x, z, forward.Magnitude) * 2
				g.part.CFrame = CFrame.lookAt(center, center + forward, upward)
				if not g.outline then
					g.outline = Instance.new("SelectionBox")
					g.outline.Color3 = side > 0 and Color3.fromRGB(255, 140, 40) or Color3.fromRGB(60, 150, 255)
					g.outline.LineThickness, g.outline.Adornee = 0.2, g.part
					g.outline.Parent = g.part
				end
				g.outline.Visible = true
			elseif g and g.outline then
				g.outline.Visible = false
			end
		end

		local ball = objects.ball
		if Toggles.BL_Ball.Value and live.ball then
			ball = anchor("ball")
			local pos = live.ball.body.pos
			ball.part.Position = toWorld(pos)
			local shape = adorn(ball, "SphereHandleAdornment", Color3.fromRGB(255, 60, 220), 0.6)
			shape.Radius, shape.Visible = 92.75 * scale, true
			local gui, text = billboard(ball)
			gui.StudsOffsetWorldSpace = upward * (220 * scale)
			local me = live.me
			text.Text = me and me.car and ("BALL %d"):format(math.floor((pos - me.car.body.pos).Magnitude)) or "BALL"
			text.TextColor3, gui.Enabled = Color3.fromRGB(255, 255, 255), true
		elseif ball then
			if ball.shape then ball.shape.Visible = false end
			if ball.gui then ball.gui.Enabled = false end
		end
	end

	local function flipState(car)
		if car.isOnGround then return "FLIP READY", Color3.fromRGB(67, 194, 127) end
		if car.hasFlipped or car.hasDoubleJumped then return "NO FLIP", Color3.fromRGB(224, 72, 63) end
		if not car.hasJumped then return "FLIP RESET", Color3.fromRGB(255, 60, 220) end
		local left = 1.25 - (car.airTimeSinceJump or 0)
		if left > 0 then return ("FLIP %.1fs"):format(left), Color3.fromRGB(19, 178, 249) end
		return "FLIP EXPIRED", Color3.fromRGB(224, 72, 63)
	end

	local function render()
		local w = world()
		if not w then return end
		local live = buildLive(w)
		local me = live.me
		local car = me and me.car
		if car and Toggles.BL_Line.Value and live.ball then
			line(car.body.pos, live.ball.body.pos, Color3.fromRGB(255, 255, 255))
		end
		if car and Toggles.BL_Flip.Value then
			local text, color = flipState(car)
			local size = workspace.CurrentCamera.ViewportSize
			local t = draw("Text")
			t.Position, t.Text, t.Color, t.Visible = Vector2.new(size.X / 2, size.Y * 0.72) + overlayOffset, text, color, true
		end
		if Toggles.BL_OppFlip.Value then
			for _, e in live.cars do
				if e ~= me and me and e.team ~= me.team and not e.car.isDemoed then
					local text, color = flipState(e.car)
					label(e.car.body.pos + vector.create(0, 0, 150), text, color)
				end
			end
		end
	end

	local lastError
	local conn = RunService.RenderStepped:Connect(function()
		local boxOk, boxErr = pcall(updateHitbox)
		if not boxOk and boxErr ~= lastError then
			lastError = boxErr
			warn("[Milka] hitbox: " .. tostring(boxErr))
		end
		local visOk, visErr = pcall(updateVisuals)
		if not visOk and visErr ~= lastError then
			lastError = visErr
			warn("[Milka] 3D visuals: " .. tostring(visErr))
		end
		if not hasDrawing then return end
		used.Line, used.Text = 0, 0
		local ok, err = pcall(render)
		if not ok and err ~= lastError then
			lastError = err
			warn("[Milka] Other tab visuals: " .. tostring(err))
			stateLabel:SetText("Error: " .. tostring(err))
		end
		for kind, list in pool do
			for i = used[kind] + 1, #list do list[i].Visible = false end
		end
	end)

	App.stopExtras = function()
		shown = false
		conn:Disconnect()
		afkConn:Disconnect()
		if hitPart then hitPart:Destroy() end
		folder3d:Destroy()
		for _, list in pool do
			for _, o in list do pcall(function() o:Remove() end) end
		end
	end
end

-- ===== saved settings =====
do
	local FILE = "Nightline/settings.json"
	-- AIDrive and recording are left out on purpose: nothing starts by itself
	local TOGGLES = {"ShowLines", "AutoBudget", "Kickoffs", "Lockstep", "MilkaDefense", "MilkaBoost", "MilkaAerials",
		"RippleMemory", "SSLFlick", "SSLReset", "SSLDribble", "AutoFlip", "AutoRecover", "BallPath", "BoostESP",
		"LessonsAll", "Trainer", "BL_Pads", "BL_Line", "BL_Hitbox", "BL_Flip", "BL_OppFlip", "BL_PadBox",
		"BL_Goals", "BL_Ball", "BL_Skip", "BL_AFK"}
	local OPTIONS = {"Brain", "Randomness", "Side", "Budget", "FlipRange", "PathSeconds", "BenchSecs",
		"LessonSeconds", "StudentLimit", "BL_OffX", "BL_OffY"}

	local ok, saved = pcall(function() return Http:JSONDecode(readfile(FILE)) end)
	if ok and type(saved) == "table" then
		for _, k in OPTIONS do
			local v = saved[k]
			if v ~= nil and Options[k] and (k ~= "Brain" or table.find(BRAIN_NAMES, v)) then
				pcall(function() Options[k]:SetValue(v) end)
			end
		end
		for _, k in TOGGLES do
			if saved[k] ~= nil and Toggles[k] then pcall(function() Toggles[k]:SetValue(saved[k]) end) end
		end
	end

	local running, last = true, nil
	task.spawn(function()
		local ticks = 0
		while running do
			ticks += 1
			if ticks % 10 == 0 then
				pcall(function()
					local data = {}
					for _, k in TOGGLES do if Toggles[k] then data[k] = Toggles[k].Value end end
					for _, k in OPTIONS do if Options[k] then data[k] = Options[k].Value end end
					local text = Http:JSONEncode(data)
					if text ~= last then writefile(FILE, text) last = text end
				end)
			end
			task.wait(0.2)
		end
	end)

	App.stopPower = function()
		running = false
	end
end

function App.unload()
	alive = false
	if App.stopPower then pcall(App.stopPower) end
	if App.stopRecordTab then pcall(App.stopRecordTab) end
	if App.stopExtras then pcall(App.stopExtras) end
	benching = false
	pcall(function() renderConn:Disconnect() end)
	pcall(function() visConn:Disconnect() end)
	pcall(function() tpConn:Disconnect() end)
	for _, d in vlines do pcall(function() d:Remove() end) end
	for _, d in vtexts do pcall(function() d:Remove() end) end
	if landing then pcall(function() landing:Remove() end) end
	D.assist, D.assistWanted = nil, false
	for _, l in lines do pcall(function() l:Remove() end) end
	pcall(D.destroy)
	if getgenv().NightlineResearch == App then getgenv().NightlineResearch = nil end
end
Library:OnUnload(App.unload)

say("Ready. Enter a supported physics world and press F to let the AI drive.")

end)(MODULES)

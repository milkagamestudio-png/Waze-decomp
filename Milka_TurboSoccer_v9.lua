-- Milka: Turbo Soccer
-- Basé sur Nightline Research: Turbo Soccer / Nightline UI (Night Studios, etherealhub.cc), CC BY-NC-SA 4.0.
-- flyguy (adventure-gpt, MIT), Nexto/Necto (Rolv-Arild, CC BY-NC-SA 4.0), Wolvot (memik.0), Ripple (Rolv-Arild; Luau port from Catware). Usage non commercial.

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
MODULES['necto'] = function(...)

return function(Nexto)
	local Necto = {Name = "Necto"}
	local linear, linearAt = Nexto.linear, Nexto.linearAt
	local put, hasFlip, VECS = Nexto.put, Nexto.hasFlip, Nexto.VECS
	local SIZES = {4096, 128, 16384, 128, 3072, 128, 16384, 128, 49152, 384, 16384, 128, 32768, 256, 32768, 128, 1536, 12}
	local KEYS = {"qp0w", "qp0b", "qp2w", "qp2b", "kv0w", "kv0b", "kv2w", "kv2b", "inW", "inB", "outW", "outB",
		"l1w", "l1b", "l2w", "l2b", "headw", "headb"}

	function Necto.load(b64)
		local dec = (crypt and crypt.base64decode) or base64_decode
		local buf = buffer.fromstring(dec(b64))
		local W, off = {}, 0
		for k, n in SIZES do
			local t = table.create(n)
			for i = 1, n do t[i] = buffer.readf32(buf, off) off += 4 end
			W[KEYS[k]] = t
		end
		assert(off == buffer.len(buf), "Necto weights have the wrong size")
		Necto.W = W
		return Necto
	end

	local linearSparse, attend = Nexto.linearSparse, Nexto.attend
	local t1, t2 = table.create(256, 0), table.create(128, 0)
	local E = {}
	function Necto.forward(q, kv, pause)
		local W, N = Necto.W, #kv
		local x = linear(W.qp2w, W.qp2b, linear(W.qp0w, W.qp0b, q, 32, 128, table.create(128, 0), true), 128, 128, table.create(128, 0), true)
		local Q = linearAt(W.inW, W.inB, 0, x, 128, 128, table.create(128, 0))
		for j = #E + 1, N do E[j] = table.create(128, 0) end
		for j = 1, N do
			linear(W.kv2w, W.kv2b, linearSparse(W.kv0w, W.kv0b, kv[j], 24, 128, t2, true), 128, 128, E[j], true)
			if pause and j % 4 == 0 then pause() end
		end
		local out, attn = table.create(128, 0), table.create(N, 0)
		attend(Q, W.inW, W.inB, E, N, out, attn)
		linear(W.outW, W.outB, out, 128, 128, t2, false)
		for i = 1, 128 do x[i] += t2[i] end
		linear(W.l1w, W.l1b, x, 128, 256, t1, true)
		linear(W.l2w, W.l2b, t1, 256, 128, t2, false)
		for i = 1, 128 do x[i] += t2[i] if x[i] < 0 then x[i] = 0 end end
		return linear(W.headw, W.headb, x, 128, 12, table.create(12, 0), false), attn
	end

	local boostTimers, demoTimer = {}, 0
	function Necto.reset() boostTimers, demoTimer = {}, 0 end

	function Necto.observe(w, prev, invert)
		local kv, names = {}, {}
		local ball = table.create(24, 0)
		ball[4] = 1
		put(ball, 6, w.ball.body.pos) put(ball, 9, w.ball.body.vel) put(ball, 18, w.ball.body.angVel)
		table.insert(kv, ball) table.insert(names, "ball")
		local car, body = w.car, w.car.body
		local me = table.create(24, 0)
		me[1], me[2] = 1, 1
		put(me, 6, body.pos) put(me, 9, body.vel) put(me, 12, body.fwd) put(me, 15, body.up) put(me, 18, body.angVel)
		me[21] = (car.boost or 0) / 100
		if demoTimer <= 0 then demoTimer = 3 else demoTimer = math.max(demoTimer - 8 / 120, 0) end
		me[22] = demoTimer / 10
		me[23] = car.isOnGround and 1 or 0
		me[24] = hasFlip(car)
		table.insert(kv, me) table.insert(names, "you")
		for i, p in w.pads.pads do
			local r = table.create(24, 0)
			r[5] = 1
			put(r, 6, p.pos)
			r[21] = p.isBig and 1 or 0.12
			local active = p.isActive and 1 or 0
			local t = boostTimers[i] or 0
			if active == 1 and t == 0 then t = p.isBig and 1 or 0.4 end
			t *= active
			r[22] = t
			boostTimers[i] = math.max(t - 8 / 1200, 0)
			table.insert(kv, r) table.insert(names, (p.isBig and "big boost " or "small boost ") .. i)
		end
		for _, grp in {{w.teammates, 2, "teammate"}, {w.opponents, 3, "opponent"}} do
			for _, oc in grp[1] or {} do
				local ob, r = oc.body, table.create(24, 0)
				r[grp[2]] = 1
				put(r, 6, ob.pos) put(r, 9, ob.vel) put(r, 12, ob.fwd) put(r, 15, ob.up) put(r, 18, ob.angVel)
				r[21] = (oc.boost or 0) / 100
				r[22] = oc.isDemoed and 0.3 or 0
				r[23] = oc.isOnGround and 1 or 0
				r[24] = hasFlip(oc)
				table.insert(kv, r) table.insert(names, grp[3])
			end
		end
		for _, r in kv do
			if invert then for _, i in VECS do r[i], r[i + 1] = -r[i], -r[i + 1] end end
			for i = 6, 11 do r[i] /= 2300 end
			for i = 18, 20 do r[i] /= 5.5 end
		end
		local q = table.create(32, 0)
		for i = 1, 24 do q[i] = me[i] end
		for i = 1, 8 do q[24 + i] = prev[i] end
		for _, r in kv do for i = 6, 11 do r[i] -= q[i] end end
		return q, kv, names
	end

	local HEADS = {{1, 3}, {4, 6}, {7, 8}, {9, 10}, {11, 12}}
	function Necto.decide(w, prev, invert, beta, pause)
		local q, kv, names = Necto.observe(w, prev, invert)
		local logits, attn = Necto.forward(q, kv, pause)
		local pick, conf = {}, 1
		for h, r in HEADS do
			local sub = {}
			for i = r[1], r[2] do table.insert(sub, logits[i]) end
			local k = Nexto.pick(sub, beta)
			local mx, sum = -math.huge, 0
			for _, v in sub do if v > mx then mx = v end end
			for _, v in sub do sum += math.exp(v - mx) end
			conf *= math.exp(sub[k] - mx) / sum
			pick[h] = k - 1
		end
		local th, st, jump, boost, hb = pick[1] - 1, pick[2] - 1, pick[3], pick[4], pick[5]
		local action = {th, st, th, st * (1 - hb), st * hb, jump, boost, hb}
		return {action = action, index = pick[1] * 48 + pick[2] * 16 + jump * 8 + boost * 4 + hb * 2 + 1, confidence = conf,
			attn = attn, names = names, logits = logits, entities = #kv}
	end

	return Necto
end

end
MODULES['flyguy'] = function(...)

return function(Nexto)
	local Fly = {Name = "flyguy"}

	local ACTIONS = {}
	for _, th in {-1, 0, 1} do for _, st in {-1, 0, 1} do for _, bo in {0, 1} do for _, hb in {0, 1} do
		if not (bo == 1 and th ~= 1) then table.insert(ACTIONS, {bo == 1 and 1 or th, st, 0, st, 0, 0, bo, hb}) end
	end end end end
	for _, pi in {-1, 0, 1} do for _, ya in {-1, 0, 1} do for _, ro in {-1, 0, 1} do for _, ju in {0, 1} do for _, bo in {0, 1} do
		if not (ju == 1 and ya ~= 0) and not (pi == 0 and ro == 0 and ju == 0) then
			local hb = (ju == 1 and (pi ~= 0 or ya ~= 0 or ro ~= 0)) and 1 or 0
			table.insert(ACTIONS, {bo, ya, pi, ya, ro, ju, bo, hb})
		end
	end end end end end
	assert(#ACTIONS == 90)
	Fly.Actions = ACTIONS
	local LAYOUT = {
		{"in_crow", "i4"}, {"in_ci", "u2"}, {"in_w", "f4"}, {"in_b", "f4"}, {"g0", "f4"}, {"t0", "f4"},
	}
	for k = 0, 2 do
		for _, e in {{"crow", "i4"}, {"ci", "u2"}, {"w", "f4"}, {"g", "f4"}, {"t", "f4"}, {"d", "i4"}} do
			table.insert(LAYOUT, {("h%d_%s"):format(k, e[1]), e[2]})
		end
	end
	for _, e in {{"dn", "i4"}, {"ow", "f4"}, {"ob", "f4"}} do table.insert(LAYOUT, e) end
	local SIZES = {16895, 270304, 270304, 16894, 16894, 16894,
		16895, 771482, 771482, 46393, 46393, 46393,
		46394, 2569085, 2569085, 37748, 37748, 37748,
		37749, 347491, 347491, 1332, 1332, 1332,
		1332, 119880, 90}
	local N0, OBS = 16894, 517
	local HOPN = {46393, 37748, 1332}

	local B, T = {}, {}
	function Fly.load(b64)
		local dec = (crypt and crypt.base64decode) or base64_decode
		local buf = buffer.fromstring(dec(b64))
		local off = 0
		for i, e in LAYOUT do
			local name, kind, n = e[1], e[2], SIZES[i]
			local width = kind == "u2" and 2 or 4
			if n > 200000 then
				local b = buffer.create(n * width)
				buffer.copy(b, 0, buf, off, n * width)
				B[name] = b
			else
				local t = table.create(n)
				local rd = kind == "f4" and buffer.readf32 or kind == "i4" and buffer.readi32 or buffer.readu16
				for j = 1, n do t[j] = rd(buf, off + (j - 1) * width) end
				T[name] = t
			end
			off += n * width
		end
		assert(off == buffer.len(buf), "flyguy weights have the wrong size")
		return Fly
	end

	local drive, h0 = table.create(N0, 0), table.create(N0, 0)
	local zs = {table.create(HOPN[1], 0), table.create(HOPN[2], 0), table.create(HOPN[3], 0)}
	local hs = {table.create(HOPN[1], 0), table.create(HOPN[2], 0), table.create(HOPN[3], 0)}
	Fly.lastSteps = 0
	Fly.ghost = false
	Fly.lastFiring = 0

	function Fly.forward(x, pause)
		local inCrow, inW, inB, g0, t0 = T.in_crow, B.in_w, T.in_b, T.g0, T.t0
		local inCi = B.in_ci
		local readf, readu = buffer.readf32, buffer.readu16
		for r = 1, N0 do
			local a, b = inCrow[r], inCrow[r + 1] - 1
			local s = inB[r]
			for j = a, b do s += readf(inW, j * 4) * x[readu(inCi, j * 2) + 1] end
			drive[r] = s
			local v = g0[r] * s - t0[r]
			h0[r] = v > 0 and v or 0
			if pause and r % 2048 == 0 then pause() end
		end
		local h, steps, firing = h0, 0, 0
		for k = 1, 3 do
			local p = "h" .. (k - 1) .. "_"
			local crow, ci, w = T[p .. "crow"], B[p .. "ci"], B[p .. "w"]
			local gain, thr, drow = T[p .. "g"], T[p .. "t"], T[p .. "d"]
			local z, n = zs[k], HOPN[k]
			for i = 1, n do z[i] = 0 end
			for s = 1, #crow - 1 do
				local v = h[s]
				if v > 0 then
					firing += 1
					local a, b = crow[s], crow[s + 1] - 1
					for j = a, b do
						local t = readu(ci, j * 2) + 1
						z[t] += readf(w, j * 4) * v
					end
					steps += b - a + 1
					if pause and firing % 64 == 0 then pause() end
				end
			end
			local out = hs[k]
			for i = 1, n do
				local d = drow[i]
				local zi = z[i]
				if d >= 0 then zi += drive[d + 1] end
				local v = gain[i] * zi - thr[i]
				out[i] = v > 0 and v or 0
			end
			h = out
		end
		Fly.lastSteps, Fly.lastFiring = steps, firing
		local dn, ow, ob = T.dn, T.ow, T.ob
		local nd = #dn
		local logits = table.create(90, 0)
		for a = 1, 90 do
			local s, base = ob[a], (a - 1) * nd
			for i = 1, nd do
				local v = h[dn[i] + 1]
				if v > 0 then s += ow[base + i] * v end
			end
			logits[a] = s
		end
		return logits
	end

	local FX, FY, FZ = 4096, 5120, 2044
	local DIST, VEL, BVEL, ANG, BANG = 5000, 2300, 6000, 5.5, 6
	local BALL_R, GRAV, REST, DRAG = 92.75, 650, 0.6, 0.03
	local PADS = {{0, -4240}, {-1792, -4184}, {1792, -4184}, {-3072, -4096}, {3072, -4096}, {-940, -3308}, {940, -3308},
		{0, -2816}, {-3584, -2484}, {3584, -2484}, {-1788, -2300}, {1788, -2300}, {-2048, -1036}, {2048, -1036}, {0, -1024},
		{-3584, 0}, {-1024, 0}, {1024, 0}, {3584, 0}, {0, 1024}, {-2048, 1036}, {2048, 1036}, {-1788, 2300}, {1788, 2300},
		{-3584, 2484}, {3584, 2484}, {0, 2816}, {-940, 3308}, {940, 3308}, {-3072, 4096}, {3072, 4096}, {-1792, 4184},
		{1792, 4184}, {0, 4240}}
	local PADZ = {}
	for i, p in PADS do PADZ[i] = (math.abs(p[1]) == 3072 or math.abs(p[1]) == 3584) and math.abs(p[2]) ~= 2484 and 73 or 70 end
	local COOLDOWN = {}
	for i = 1, 34 do COOLDOWN[i] = PADZ[i] == 73 and 10 or 4 end

	local padMap, padMapInvert = nil, nil
	local function mapPads(w, invert)
		if padMap and padMapInvert == invert then return padMap end
		padMap, padMapInvert = {}, invert
		for i, p in PADS do
			local x, y = p[1], p[2]
			if invert then x, y = -x, -y end
			local best, bd = nil, math.huge
			for j, gp in w.pads.pads do
				local d = math.abs(gp.pos.X - x) + math.abs(gp.pos.Y - y)
				if d < bd then best, bd = j, d end
			end
			padMap[i] = best
		end
		return padMap
	end
	Fly.resetPads = function() padMap = nil end

	local function fold(x, lim)
		local m = (x + lim) % (4 * lim)
		return m < 2 * lim and m - lim or 3 * lim - m
	end

	local x = table.create(OBS, 0)
	function Fly.observe(w, prev, invert)
		for i = 1, OBS do x[i] = 0 end
		local car, b = w.car, w.car.body
		local m = invert and -1 or 1
		local function v3(v) return v.X * m, v.Y * m, v.Z end
		local px, py, pz = v3(b.pos)
		local vx, vy, vz = v3(b.vel)
		local ax, ay, az = v3(b.angVel)
		local fx, fy, fz = v3(b.fwd)
		local ux, uy, uz = v3(b.up)
		local rx, ry, rz = uy * fz - uz * fy, uz * fx - ux * fz, ux * fy - uy * fx
		local function loc(a, bb, c) return fx * a + fy * bb + fz * c, rx * a + ry * bb + rz * c, ux * a + uy * bb + uz * c end
		local i = 0
		local function put(...) for _, v in {...} do i += 1 x[i] = v end end
		put(px / FX, py / FY, pz / FZ, vx / VEL, vy / VEL, vz / VEL, ax / ANG, ay / ANG, az / ANG, fx, fy, fz, ux, uy, uz)
		local lx, ly, lz = loc(vx, vy, vz) put(lx / VEL, ly / VEL, lz / VEL)
		lx, ly, lz = loc(ax, ay, az) put(lx / ANG, ly / ANG, lz / ANG)
		put((car.boost or 0) / 100)
		local onGround = car.isOnGround and true or false
		local jumped, dbl, flipped = car.hasJumped and true or false, car.hasDoubleJumped and true or false, car.hasFlipped and true or false
		local can, left
		if jumped then
			local timeout = 1.25 - (car.airTimeSinceJump or 0)
			can = not onGround and not flipped and not dbl and timeout > 0
			left = math.clamp(timeout, 0, 1.25)
		else
			can = not onGround and not flipped and not dbl
			left = 1.25
		end
		local function f(v) return v and 1 or 0 end
		put(f(onGround), f(jumped), f(dbl), f(flipped), f(car.isJumping), f(car.isFlipping), f(can), f(car.isSupersonic), f(car.isDemoed))
		put(can and left / 1.25 or 0, car.isDemoed and (car.demoTimer or 0) / 3 or 0)

		local ball = w.ball.body
		local bx, by, bz = v3(ball.pos)
		local bvx, bvy, bvz = v3(ball.vel)
		local bax, bay, baz = v3(ball.angVel)
		put(bx / FX, by / FY, bz / FZ, bvx / BVEL, bvy / BVEL, bvz / BVEL, bax / BANG, bay / BANG, baz / BANG)
		local relx, rely, relz = bx - px, by - py, bz - pz
		put(relx / DIST, rely / DIST, relz / DIST)
		lx, ly, lz = loc(relx, rely, relz) put(lx / DIST, ly / DIST, lz / DIST)
		local rvx, rvy, rvz = bvx - vx, bvy - vy, bvz - vz
		put(rvx / VEL, rvy / VEL, rvz / VEL)
		lx, ly, lz = loc(rvx, rvy, rvz) put(lx / VEL, ly / VEL, lz / VEL)
		put(math.sqrt(relx * relx + rely * rely + relz * relz) / DIST)
		lx, ly, lz = loc(0 - px, 5120 - py, 321 - pz) put(lx / DIST, ly / DIST, lz / DIST)
		lx, ly, lz = loc(0 - px, -5120 - py, 321 - pz) put(lx / DIST, ly / DIST, lz / DIST)

		local map = mapPads(w, invert)
		for k = 1, 34 do local p = w.pads.pads[map[k]] put(p and p.isActive and 1 or 0) end
		for k = 1, 34 do
			local p = w.pads.pads[map[k]]
			local t = 0
			if p and not p.isActive then
				local cd = tonumber(p.cooldown) or 0
				if cd > COOLDOWN[k] + 0.5 then cd /= 120 end
				t = math.clamp(cd, 0, COOLDOWN[k])
			end
			put(t / 10)
		end
		for k = 1, 8 do put(prev[k]) end
		local dists = {}
		for k = 1, 34 do
			local dx, dy, dz = PADS[k][1] - px, PADS[k][2] - py, PADZ[k] - pz
			lx, ly, lz = loc(dx, dy, dz) put(lx / DIST, ly / DIST, lz / DIST)
			dists[k] = math.sqrt(dx * dx + dy * dy + dz * dz) / DIST
		end
		for k = 1, 34 do put(dists[k]) end

		local path = {}
		for _, t in {0.5, 1, 1.5, 2} do
			local fct = (1 - math.exp(-DRAG * t)) / DRAG
			local qx = fold(bx + bvx * fct, FX - BALL_R)
			local qy = fold(by + bvy * fct, FY - BALL_R)
			local z0 = math.max(bz, BALL_R)
			local tb = (bvz + math.sqrt(bvz * bvz + 2 * GRAV * (z0 - BALL_R))) / GRAV
			local qz
			if t < tb then qz = z0 + bvz * t - 0.5 * GRAV * t * t
			else
				local reb, s = -REST * (bvz - GRAV * tb), t - tb
				qz = BALL_R + reb * s - 0.5 * GRAV * s * s
			end
			qz = math.clamp(qz, BALL_R, FZ - BALL_R)
			table.insert(path, {qx, qy, qz})
		end
		for _, q in path do put(q[1] / FX, q[2] / FY, q[3] / FZ) end
		for _, q in path do lx, ly, lz = loc(q[1] - px, q[2] - py, q[3] - pz) put(lx / DIST, ly / DIST, lz / DIST) end
		assert(i == 297, "flyguy observation layout is off: " .. i)

		if Fly.ghost then
			local gx, gy, gz = 0, 5000, 17
			local orx, ory, orz = gx - px, gy - py, gz - pz
			local ovx, ovy, ovz = -vx, -vy, -vz
			put(1, 0, orx / DIST, ory / DIST, orz / DIST)
			lx, ly, lz = loc(orx, ory, orz) put(lx / DIST, ly / DIST, lz / DIST)
			put(ovx / VEL, ovy / VEL, ovz / VEL)
			lx, ly, lz = loc(ovx, ovy, ovz) put(lx / VEL, ly / VEL, lz / VEL)
			put(0, 0, 0, 0, -1, 0, 0, 0, 1, 0.33, 1, 0, 0, 0)
			put(math.sqrt(orx * orx + ory * ory + orz * orz) / DIST)
			local obx, oby, obz = bx - gx, by - gy, bz - gz
			put(obx / DIST, oby / DIST, obz / DIST, math.sqrt(obx * obx + oby * oby + obz * obz) / DIST)
			for _ = 1, 11 do put(0) end
			assert(i == 341)
		end
		return x
	end

	function Fly.decide(w, prev, invert, beta, pause)
		local obs = Fly.observe(w, prev, invert)
		local logits = Fly.forward(obs, pause)
		local idx = Nexto.pick(logits, beta)
		local mx, sum = -math.huge, 0
		for i = 1, 90 do if logits[i] > mx then mx = logits[i] end end
		for i = 1, 90 do sum += math.exp(logits[i] - mx) end
		return {action = ACTIONS[idx], index = idx, confidence = math.exp(logits[idx] - mx) / sum,
			logits = logits, names = nil, attn = nil, entities = 0, firing = Fly.lastFiring, steps = Fly.lastSteps}
	end

	return Fly
end

end
MODULES['chaser'] = function(...)

local Chaser = {Name = "Ball chaser (scripted)"}

function Chaser.decide(w, prev, invert)
	local b, ball = w.car.body, w.ball.body
	local goal = Vector3.new(0, invert and -5120 or 5120, 0)
	local bp = ball.pos
	local flat = Vector3.new(bp.X, bp.Y, 0)
	local toGoal = (goal - flat)
	toGoal = toGoal.Magnitude > 1 and toGoal.Unit or Vector3.new(0, 1, 0)
	local target = flat - toGoal * 140
	local to = target - b.pos
	local ang = math.atan2(to:Dot(b.right), to:Dot(b.fwd))
	local steer = math.clamp(ang * 2.5, -1, 1)
	local boost = (math.abs(ang) < 0.3 and b.vel.Magnitude < 2250 and w.car.isOnGround) and 1 or 0
	local hb = math.abs(ang) > 1.9 and 1 or 0
	return {action = {1, steer, 0, steer, 0, 0, boost, hb}, index = (boost * 2 + hb) + 1, confidence = 1,
		names = nil, attn = nil, entities = 0}
end

return Chaser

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

				if D.kickoffs and D.brain and (D.brain.Name == "Nexto" or D.brain.Name == "Milka" or D.brain.Name == "DeadCar" or D.brain.Name == "SSL" or D.brain.Name == "Student") then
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
MODULES['wolvot'] = function(...)

return function(Nexto)
	local Wolvot = {Name = "Wolvot", flipFix = false}
	local readf = buffer.readf32
	local H = 1024

	local LAYERS = {}
	local HEAD = {nin = H, nout = 90}
	do
		local off = 0
		local function take(n) local o = off off = off + n * 4 return o end
		for block = 1, 2 do
			for i = 1, 4 do
				local L = {nin = (block == 1 and i == 1) and 109 or H, nout = H}
				L.w = take(L.nout * L.nin) L.b = take(H) L.g = take(H) L.be = take(H)
				table.insert(LAYERS, L)
			end
		end
		HEAD.w = take(HEAD.nout * H) HEAD.b = take(HEAD.nout)
		Wolvot.Bytes = off
	end

	local ACTIONS = {}
	for _, th in {-1, 0, 1} do for _, st in {-1, 0, 1} do for _, bo in {0, 1} do for _, hb in {0, 1} do
		if not (bo == 1 and th ~= 1) then table.insert(ACTIONS, {bo == 1 and 1 or th, st, 0, st, 0, 0, bo, hb}) end
	end end end end
	for _, pi in {-1, 0, 1} do for _, ya in {-1, 0, 1} do for _, ro in {-1, 0, 1} do for _, ju in {0, 1} do for _, bo in {0, 1} do
		if not (ju == 1 and ya ~= 0) and not (pi == 0 and ro == 0 and ju == 0) then
			local hb = (ju == 1 and (pi ~= 0 or ya ~= 0 or ro ~= 0)) and 1 or 0
			table.insert(ACTIONS, {bo, ya, pi, ya, ro, ju, bo, hb})
		end
	end end end end end
	assert(#ACTIONS == 90)
	Wolvot.Actions = ACTIONS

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

	function Wolvot.load(b64)
		local dec = (crypt and crypt.base64decode) or base64_decode
		local buf
		if dec then
			local ok, bytes = pcall(dec, b64)
			if ok and type(bytes) == "string" then buf = buffer.fromstring(bytes) end
		end
		if not buf then buf = b64decode(b64) end
		assert(buffer.len(buf) >= Wolvot.Bytes, "Wolvot weights file is too small or damaged")
		Wolvot.buf = buf
		return Wolvot
	end

	local function layer(L, x, out, pause)
		local buf, nin, nout = Wolvot.buf, L.nin, L.nout
		local n4 = nin - nin % 4
		for o = 0, nout - 1 do
			local k = L.w + o * nin * 4
			local s = readf(buf, L.b + o * 4)
			for i = 1, n4, 4 do
				s = s + readf(buf, k) * x[i] + readf(buf, k + 4) * x[i + 1] + readf(buf, k + 8) * x[i + 2] + readf(buf, k + 12) * x[i + 3]
				k = k + 16
			end
			for i = n4 + 1, nin do
				s = s + readf(buf, k) * x[i]
				k = k + 4
			end
			out[o + 1] = s
			if pause and o % 64 == 63 then pause() end
		end
		local mu = 0
		for i = 1, nout do mu = mu + out[i] end
		mu = mu / nout
		local var = 0
		for i = 1, nout do
			local d = out[i] - mu
			var = var + d * d
		end
		local inv = 1 / math.sqrt(var / nout + 1e-5)
		for i = 1, nout do
			local v = (out[i] - mu) * inv * readf(buf, L.g + (i - 1) * 4) + readf(buf, L.be + (i - 1) * 4)
			out[i] = v > 0 and v or 0
		end
	end

	local bufA, bufB = table.create(H, 0), table.create(H, 0)
	function Wolvot.forward(obs, pause)
		local x = obs
		for i = 1, 8 do
			local out = (i % 2 == 1) and bufA or bufB
			layer(LAYERS[i], x, out, pause)
			x = out
		end
		local buf = Wolvot.buf
		local logits = table.create(90, 0)
		for o = 0, 89 do
			local k = HEAD.w + o * H * 4
			local s = readf(buf, HEAD.b + o * 4)
			for i = 1, H, 4 do
				s = s + readf(buf, k) * x[i] + readf(buf, k + 4) * x[i + 1] + readf(buf, k + 8) * x[i + 2] + readf(buf, k + 12) * x[i + 3]
				k = k + 16
			end
			logits[o + 1] = s
		end
		return logits
	end

	local PADS = {{0, -4240, 70}, {-1792, -4184, 70}, {1792, -4184, 70}, {-3072, -4096, 73}, {3072, -4096, 73}, {-940, -3308, 70},
		{940, -3308, 70}, {0, -2816, 70}, {-3584, -2484, 70}, {3584, -2484, 70}, {-1788, -2300, 70}, {1788, -2300, 70},
		{-2048, -1036, 70}, {0, -1024, 70}, {2048, -1036, 70}, {-3584, 0, 73}, {-1024, 0, 70}, {1024, 0, 70}, {3584, 0, 73},
		{-2048, 1036, 70}, {0, 1024, 70}, {2048, 1036, 70}, {-1788, 2300, 70}, {1788, 2300, 70}, {-3584, 2484, 70},
		{3584, 2484, 70}, {0, 2816, 70}, {-940, 3310, 70}, {940, 3308, 70}, {-3072, 4096, 73}, {3072, 4096, 73},
		{-1792, 4184, 70}, {1792, 4184, 70}, {0, 4240, 70}}

	local padMap, timers, prevActive, lastTick
	function Wolvot.resetPads() padMap = nil end
	function Wolvot.reset()
		padMap, lastTick = nil, nil
		timers, prevActive = table.create(34, 0), table.create(34, false)
		Wolvot.raw = {0, 0, 0, 0, 0, 0, 0, 0}
	end
	Wolvot.reset()

	local function mapPads(w)
		if padMap then return padMap end
		padMap = {}
		for j, p in PADS do
			local best, bd = nil, math.huge
			for gi, gp in w.pads.pads do
				local d = math.abs(gp.pos.X - p[1]) + math.abs(gp.pos.Y - p[2])
				if d < bd then best, bd = gi, d end
			end
			padMap[j] = best
		end
		return padMap
	end

	local function updatePads(w)
		local map = mapPads(w)
		local tick = w.tick or 0
		local dt = (lastTick and tick >= lastTick) and (tick - lastTick) / 120 or 0
		lastTick = tick
		for j = 1, 34 do
			local gp = w.pads.pads[map[j]]
			local active = gp and gp.isActive and true or false
			if active then
				timers[j] = 0
			elseif prevActive[j] then
				timers[j] = PADS[j][3] == 73 and 10 or 4
			else
				timers[j] = math.max(0, timers[j] - dt)
			end
			prevActive[j] = active
		end
	end

	function Wolvot.track(w) updatePads(w) end

	local function player(o, n, car, bx, by, bz, bvx, bvy, bvz, m)
		local b = car.body
		local px, py, pz = b.pos.X * m, b.pos.Y * m, b.pos.Z
		local vx, vy, vz = b.vel.X * m, b.vel.Y * m, b.vel.Z
		local ax, ay, az = b.angVel.X * m, b.angVel.Y * m, b.angVel.Z
		local fx, fy, fz = b.fwd.X * m, b.fwd.Y * m, b.fwd.Z
		local ux, uy, uz = b.up.X * m, b.up.Y * m, b.up.Z
		local lx, ly, lz = uy * fz - uz * fy, uz * fx - ux * fz, ux * fy - uy * fx
		local rx, ry, rz = bx - px, by - py, bz - pz
		local rvx, rvy, rvz = bvx - vx, bvy - vy, bvz - vz
		local v = {
			px / 5000, py / 5000, pz / 5000, fx, fy, fz, ux, uy, uz,
			vx / 2300, vy / 2300, vz / 2300, ax / 3, ay / 3, az / 3,
			(ax * fx + ay * fy + az * fz) / 3, (ax * lx + ay * ly + az * lz) / 3, (ax * ux + ay * uy + az * uz) / 3,
			(rx * fx + ry * fy + rz * fz) / 5000, (rx * lx + ry * ly + rz * lz) / 5000, (rx * ux + ry * uy + rz * uz) / 5000,
			(rvx * fx + rvy * fy + rvz * fz) / 2300, (rvx * lx + rvy * ly + rvz * lz) / 2300, (rvx * ux + rvy * uy + rvz * uz) / 2300,
			(car.boost or 0) / 100,
			car.isOnGround and 1 or 0,
			(car.hasDoubleJumped or car.hasFlipped) and 0 or 1,
			car.isDemoed and 1 or 0,
			car.hasJumped and 1 or 0,
		}
		for i = 1, 29 do o[n + i] = v[i] end
	end

	local obs = table.create(109, 0)
	function Wolvot.observe(w, prev, invert)
		local m = invert and -1 or 1
		local ball = w.ball.body
		local bx, by, bz = ball.pos.X * m, ball.pos.Y * m, ball.pos.Z
		local bvx, bvy, bvz = ball.vel.X * m, ball.vel.Y * m, ball.vel.Z
		local bax, bay, baz = ball.angVel.X * m, ball.angVel.Y * m, ball.angVel.Z
		obs[1], obs[2], obs[3] = bx / 5000, by / 5000, bz / 5000
		obs[4], obs[5], obs[6] = bvx / 2300, bvy / 2300, bvz / 2300
		obs[7], obs[8], obs[9] = bax / 3, bay / 3, baz / 3
		for k = 1, 8 do obs[9 + k] = prev[k] or 0 end
		updatePads(w)
		for i = 1, 34 do
			local j = invert and (35 - i) or i
			obs[17 + i] = prevActive[j] and 1 or 1 / (1 + timers[j])
		end
		player(obs, 51, w.car, bx, by, bz, bvx, bvy, bvz, m)

		local opp, best = nil, math.huge
		for _, c in w.opponents or {} do
			local p = c.body.pos
			local d = (p.X - ball.pos.X) ^ 2 + (p.Y - ball.pos.Y) ^ 2 + (p.Z - ball.pos.Z) ^ 2
			if d < best then opp, best = c, d end
		end
		if opp then
			player(obs, 80, opp, bx, by, bz, bvx, bvy, bvz, m)
		else
			for i = 81, 109 do obs[i] = 0 end
		end
		return obs
	end

	function Wolvot.decide(w, prev, invert, beta, pause)
		local x = Wolvot.observe(w, Wolvot.raw, invert)
		local logits = Wolvot.forward(x, pause)
		local idx = Nexto.pick(logits, beta)
		local mx, sum = -math.huge, 0
		for i = 1, 90 do if logits[i] > mx then mx = logits[i] end end
		for i = 1, 90 do sum = sum + math.exp(logits[i] - mx) end
		local raw = ACTIONS[idx]
		Wolvot.raw = raw
		local act = raw

		if Wolvot.flipFix and w.car.isOnGround and raw[6] > 0 and math.abs(raw[3]) > 0
			and math.abs(raw[4]) < 0.1 and math.abs(raw[5]) < 0.1 then
			act = {raw[1], raw[2], -raw[3], raw[4], raw[5], raw[6], raw[7], raw[8]}
		end
		return {action = act, index = idx, confidence = math.exp(logits[idx] - mx) / sum,
			names = nil, attn = nil, entities = 0}
	end

	return Wolvot
end

end
MODULES['milka'] = function(...)

return function(Nexto)
	local Milka = {Name = "Milka", airOn = true, height = 550, wolvot = nil}
	local mode, held = "nexto", 0

	local function wantAir(w)
		local car, ball = w.car, w.ball.body
		local dist = (ball.pos - car.body.pos).Magnitude
		local bz, onGround = ball.pos.Z, car.isOnGround
		if mode == "wolvot" then
			if held < 3 then return true end
			if onGround and (bz < Milka.height * 0.8 or dist > 3500) then return false end
			if not onGround and (bz < 250 or dist > 4500) then return false end
			return true
		end
		if bz > Milka.height and dist < 2600 then return true end
		if not onGround and bz > Milka.height * 0.7 and dist < 3500 then return true end
		return false
	end

	function Milka.decide(w, prev, invert, beta, pause)
		local wv = Milka.wolvot
		local useAir = Milka.airOn and wv ~= nil
		if wv then wv.track(w) end
		local newMode = (useAir and wantAir(w)) and "wolvot" or "nexto"
		if newMode ~= mode then
			mode, held = newMode, 0
			if mode == "wolvot" then wv.raw = prev end
		end
		held = held + 1
		local res
		if mode == "wolvot" then
			res = wv.decide(w, prev, invert, beta, pause)
			res.source = "Wolvot"
		else
			res = Nexto.decide(w, prev, invert, beta, pause)
			res.source = "Nexto"
		end
		return res
	end

	function Milka.reset()
		mode, held = "nexto", 0
		if Milka.wolvot then Milka.wolvot.reset() end
	end
	function Milka.resetPads() if Milka.wolvot then Milka.wolvot.resetPads() end end

	return Milka
end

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
				-- FIX: sa propre voiture en coordonnees du terrain (sinon position toujours 0,0,0)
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
		for j = 1, 8 do actions[(step - 1) * 8 + j] = q[7 - step][j] end -- FIX: la plus recente en premier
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
	local Brain = {Name = "Ripple", trackActions = true, Total = 1054740, tickSkip = 4} -- FIX: decide tous les 4 ticks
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

-- outils partages par Mirror, Student et l'enregistreur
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

-- Mirror : reflet de la voiture adverse par rapport a la ligne mediane (y -> -y).
-- Il pilote avec les commandes du jeu : il suit le reflet, il ne teleporte pas la voiture.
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

	-- nez vers f, toit vers u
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
			return result(ZERO, "Mirror : pas d'adversaire")
		end
		local ob = opp.body
		local tPos, tVel = reflect(ob.pos), reflect(ob.vel)
		local tFwd, tUp = reflect(ob.fwd), reflect(ob.up)
		local ctl = opp.controls
		local boosting = opp.isBoosting or (ctl and ctl.boost) or false

		-- copie des sauts et des flips de l'adversaire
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
			return result({1, 0, 0, 0, 0, 1, boosting and 1 or 0, 0}, "Mirror : saut")
		elseif step == "release" then
			return result({1, 0, 0, 0, 0, 0, boosting and 1 or 0, 0}, "Mirror : saut")
		elseif step then
			if jumpedLast then
				table.insert(queue, 1, step)
				return result(ZERO, "Mirror : saut")
			end
			return result({1, 0, step[1], step[2], 0, 1, boosting and 1 or 0, 0}, "Mirror : flip")
		end

		if not car.isOnGround then
			local pitch, yaw, roll = aim(b, tFwd, tUp)
			local need = tVel + err * 2 - b.vel
			local boost = b.fwd:Dot(tFwd) > 0.7 and (boosting or need:Dot(b.fwd) > 400)
			return result({1, yaw, pitch, yaw, roll, 0, boost and 1 or 0, 0}, "Mirror : air")
		end

		-- au sol : vitesse voulue = vitesse du reflet + correction de position
		local want = tVel + err * 1.5
		want = want - b.up * want:Dot(b.up)
		local speed = b.vel:Dot(b.fwd)

		if want.Magnitude < 120 then
			return result({axis(-speed / 300), 0, 0, 0, 0, 0, 0, 0}, "Mirror : arret")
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

-- Lecons du mode Trainer : des extraits {situation, commandes} valides par le joueur.
local Http = game:GetService("HttpService")
local DIR = "Nightline/lessons"
local STEP = 4

local L = {clips = {}, buffer = {}, seconds = 3, lastTick = nil, saved = {}}

-- situation decrite dans le repere de la voiture : valable pour les deux equipes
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

-- distance entre deux situations ; sol et air ne sont jamais confondus
function L.distance(a, b)
	if a[#a] ~= b[#b] then return math.huge end
	local s = 0
	for i = 1, #a - 1 do
		local d = a[i] - b[i]
		s += d * d
	end
	return math.sqrt(s)
end

-- appele a chaque tick avec les commandes reellement appliquees a ta voiture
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
	if n < 5 then return false, "Rien a enregistrer : joue ou laisse rouler le bot quelques secondes" end
	local frames = table.create(n)
	for i = #L.buffer - n + 1, #L.buffer do table.insert(frames, L.buffer[i]) end
	local file = ("%s/lesson_%d_%d.json"):format(DIR, os.time(), math.floor(os.clock() * 1000) % 100000)
	local ok, err = pcall(writefile, file, Http:JSONEncode({format = 1, step = STEP, bot = botName, frames = frames}))
	if not ok then return false, "Ecriture impossible : " .. tostring(err) end
	table.insert(L.clips, frames)
	table.insert(L.saved, {file = file, frames = frames})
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
			table.insert(L.saved, {file = file, frames = data.frames})
		end
	end
	return #L.clips
end

return L

end
MODULES['student'] = function(...)

-- Student : DeadCar + les lecons. Situation proche d'une lecon = il rejoue ce qui avait marche.
return function(DeadCar, Lessons)
	local Student = {Name = "Student", tickSkip = 4, limit = 0.6}
	local playing, cooldown = nil, 0

	function Student.reset()
		playing, cooldown = nil, 0
		DeadCar.reset()
	end

	local function result(a, source)
		return {action = a, index = 1, confidence = 1, entities = 0, source = source}
	end

	function Student.decide(w, prev, invert, beta, pause)
		local tick = w.tick or 0
		if cooldown > tick + 120 then cooldown = 0 end
		local f = not w.car.isDemoed and Lessons.features(w, invert)

		if playing then
			local i = playing.first + (tick - playing.tick) // 4
			local frame = playing.clip[i]
			local same = f and i >= playing.first and frame
			-- on tolere plus d'ecart une fois la manoeuvre lancee (saut, flip)
			if same and (frame.f[#frame.f] ~= f[#f] or Lessons.distance(f, frame.f) < Student.limit * 2) then
				return result(frame.a, "lecon")
			end
			playing, cooldown = nil, tick + 30
		end

		if f and tick >= cooldown then
			local best, clip, first = Student.limit, nil, nil
			for c, frames in Lessons.clips do
				for i = 1, #frames - 3 do
					local d = Lessons.distance(f, frames[i].f)
					if d < best then best, clip, first = d, frames, i end
				end
				if pause and c % 8 == 0 then pause() end
			end
			if clip then
				playing = {clip = clip, first = first, tick = tick}
				return result(clip[first].a, "lecon")
			end
		end

		local res = DeadCar.decide(w, prev, invert, beta, pause)
		res.source = "DeadCar " .. (res.source or "")
		return res
	end

	return Student
end

end
MODULES['recorder'] = function(...)

-- Enregistre la voiture adverse (etat + commandes si le jeu les expose) dans workspace/Nightline/recordings.
return function(Common)
	local Http = game:GetService("HttpService")
	local DIR = "Nightline/recordings"
	local STEP, CHUNK = 4, 900 -- 30 images/s, un fichier toutes les 30 s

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
MODULES['garage'] = function(...)
-- Garage : change l'apparence de TA voiture (et de la balle) cote client uniquement.
-- Utilise les modules du jeu Items / Loadout / Art et la vue du match (rebuildCar), comme le fait le jeu quand tu changes de loadout.
-- Aucune physique n'est touchee : on verifie que body/halfExtents n'ont pas change apres chaque reconstruction.
return function()
	local RS = game:GetService("ReplicatedStorage")
	local Http = game:GetService("HttpService")
	local Players = game:GetService("Players")

	local FOLDER, FILE = "Nightline", "Nightline/garage.json"
	local SLOTS = {
		{"car", "Carrosserie"}, {"wheel", "Roues"}, {"decal", "Autocollant"}, {"finish", "Finition peinture"}, {"boost", "Boost"},
		{"trail", "Traînée"}, {"hat", "Chapeau"}, {"plate", "Plaque"}, {"ball", "Balle"}, {"goal", "Explosion de but"},
	}
	local KIT = {"spoiler", "hood", "splitter", "skirts", "diffuser", "exhaust", "roof"}
	local OPTIONAL = {decal = true, hat = true, plate = true}

	local G = {SLOTS = SLOTS, KIT = KIT, revision = 0, status = "Pas encore chargé", catalog = {}}
	G.data = {enabled = false, slots = {}, colors = {}, kit = {}, presets = {}}

	local Items, Loadout, Art
	local session
	local nextScan = 0
	local originals = setmetatable({}, {__mode = "k"})
	local touched = setmetatable({}, {__mode = "k"})
	local alive = true

	-- Ajouts repris de Blashey : son du boost et explosion de but
	local SoundFx, audioTarget
	local audioNextScan = 0
	local audioTouched = setmetatable({}, {__mode = "k"})
	local MatchSession, nativeGoalStyle, goalWrapper, hookGoal
	G.audioStatus, G.goalStatus = "Son du boost : équipé", "Explosion de but : équipée"

	local function clone(t) return Http:JSONDecode(Http:JSONEncode(t)) end

	local function callGame(fn, ...)
		local get = getthreadidentity or getidentity
		local set = setthreadidentity or setidentity
		local old = get and get()
		if old and set then set(2) end
		local packed = table.pack(pcall(fn, ...))
		if old and set then set(old) end
		if not packed[1] then error(packed[2], 0) end
		return table.unpack(packed, 2, packed.n)
	end

	local function findModule(name, valid)
		local roots = {}
		local ps = Players.LocalPlayer and Players.LocalPlayer:FindFirstChild("PlayerScripts")
		if ps then
			local newest, best = nil, -1
			for _, child in ps:GetChildren() do
				local n = tonumber(child.Name:match("^Generation_(%d+)$"))
				if n and n > best and child:FindFirstChild("Client") and child:FindFirstChild("Shared") then newest, best = child, n end
			end
			if newest then roots[#roots + 1] = newest end
		end
		roots[#roots + 1] = RS
		if ps then roots[#roots + 1] = ps end
		for _, root in roots do
			for _, inst in root:GetDescendants() do
				if inst:IsA("ModuleScript") and inst.Name == name then
					local ok, m = pcall(require, inst)
					if ok and valid(m) then return m end
				end
			end
		end
	end

	function G.nativeColors()
		local ok, look = pcall(Loadout.look)
		if ok and type(look) == "table" then return look.paint, look.accent end
	end

	function G.persist()
		if getgenv then getgenv().MilkaGarageSettings = clone(G.data) end
		if type(writefile) == "function" then
			pcall(function()
				if type(isfolder) == "function" and not isfolder(FOLDER) then makefolder(FOLDER) end
				writefile(FILE, Http:JSONEncode(G.data))
			end)
		end
	end

	local function loadSaved()
		local saved = getgenv and getgenv().MilkaGarageSettings
		if type(saved) ~= "table" and type(readfile) == "function" and type(isfile) == "function" and isfile(FILE) then
			pcall(function() saved = Http:JSONDecode(readfile(FILE)) end)
		end
		if type(saved) ~= "table" then return end
		G.data.enabled = saved.enabled == true
		for _, key in {"slots", "colors", "kit", "presets"} do
			if type(saved[key]) == "table" then G.data[key] = clone(saved[key]) end
		end
	end

	function G.init()
		Items = findModule("Items", function(m) return type(m) == "table" and type(m.byId) == "table" and type(m.get) == "function" and type(m.SLOT_KIND) == "table" end)
		Loadout = findModule("Loadout", function(m) return type(m) == "table" and type(m.look) == "function" and type(m.idsFor) == "function" end)
		Art = findModule("Art", function(m) return type(m) == "table" and type(m.folder) == "function" end)
		if not (Items and Loadout and Art) then
			G.status = "Modules du jeu introuvables (Items / Loadout / Art)"
			return false, G.status
		end
		loadSaved()
		pcall(callGame, hookGoal)
		for _, s in SLOTS do
			local slot = s[1]
			local options, byLabel, byId = {"Équipé"}, {["Équipé"] = ""}, {}
			if OPTIONAL[slot] then
				options[#options + 1] = "Aucun"
				byLabel["Aucun"] = "__none"
			end
			local list = {}
			for id, item in Items.byId do
				if item.kind == (Items.SLOT_KIND[slot] or slot) then
					local usable = true
					if slot == "car" then
						usable = not id:find("_pint_", 1, true) and Art.folder("Cars", item.art) ~= nil
					elseif slot == "wheel" then
						usable = Art.folder("Wheels", item.art) ~= nil
					end
					if usable then list[#list + 1] = {id = id, name = item.name or id} end
				end
			end
			table.sort(list, function(a, b) return a.name == b.name and a.id < b.id or a.name < b.name end)
			for _, e in list do
				local label = e.name
				if byLabel[label] then label = label .. " (" .. e.id .. ")" end
				options[#options + 1] = label
				byLabel[label], byId[e.id] = e.id, label
			end
			G.catalog[slot] = {options = options, byLabel = byLabel, byId = byId}
		end
		G.status = "Prêt"
		return true
	end

	local function sessionAlive(s)
		if type(s) ~= "table" or type(s.match) ~= "table" or type(s.view) ~= "table" then return false end
		local folder = s.view.folder
		if folder and not folder:IsDescendantOf(workspace) then return false end
		local own = s.own or (s.prediction and s.prediction.localIndex) or s.index or 1
		local entry = s.match.cars and s.match.cars[own]
		local car = entry and (entry.car or entry)
		return car ~= nil and car.body ~= nil and s.view.cars ~= nil and s.view.cars[own] ~= nil
	end

	local scanInfo = ""
	local function findSession()
		if sessionAlive(session) then return session end
		session = nil
		if os.clock() < nextScan then return nil end
		nextScan = os.clock() + 3
		local best, bestTick, seen = nil, -1, 0
		local function consider(s)
			if type(s) ~= "table" or type(rawget(s, "match")) ~= "table" or type(rawget(s, "view")) ~= "table" then return end
			seen += 1
			local ok, good = pcall(function() return sessionAlive(s) and type(s.view.rebuildCar) == "function" and not s.over end)
			if ok and good then
				local tick = tonumber(s.match.tick) or 0
				if tick > bestTick then best, bestTick = s, tick end
			end
		end
		if type(filtergc) == "function" then
			local ok, list = pcall(filtergc, "table", {Keys = {"match", "view"}}, false)
			if ok and type(list) == "table" then
				for _, s in list do consider(s) end
			end
		end
		-- certains exécuteurs n'ont pas filtergc (ou il ne trouve rien) : même recherche que Blashey
		if not best and type(getgc) == "function" then
			local ok, list = pcall(getgc, true)
			if ok and type(list) == "table" then
				for _, s in list do
					if type(s) == "table" then consider(s) end
				end
			end
		end
		scanInfo = ("filtergc %s, getgc %s, parties vues %d"):format(type(filtergc) == "function" and "oui" or "non", type(getgc) == "function" and "oui" or "non", seen)
		session = best
		return best
	end

	function G.look(team)
		local ids = table.clone(Loadout.idsFor(team))
		for _, s in SLOTS do
			local slot = s[1]
			local want = G.data.slots[slot]
			if want == "__none" then
				ids[slot] = nil
			elseif want then
				local item = Items.get(want)
				if item and item.kind == (Items.SLOT_KIND[slot] or slot) then ids[slot] = want end
			end
		end
		local look = Loadout.look(ids, team)
		for _, key in {"paint", "accent"} do
			local hex = G.data.colors[key]
			if type(hex) == "string" and hex:match("^%x%x%x%x%x%x$") then
				look[key] = Color3.fromHex(hex)
				look[key == "paint" and "rawPaint" or "rawAccent"] = look[key]
			end
		end
		for _, part in KIT do
			local n = tonumber(G.data.kit[part])
			if n and n >= 0 and n <= 3 then look[part] = n > 0 and math.floor(n) or nil end
		end
		return look
	end

	local function equippedBoost(team)
		return Loadout.look(Loadout.idsFor(team), team).boost
	end

	-- Cherche l'unique objet SoundFx du jeu qui joue le son du boost
	local function boostAudio()
		if audioTarget then
			local sound = rawget(audioTarget, "boost")
			if sound and sound.Parent then return audioTarget end
			audioTarget = nil
		end
		if os.clock() < audioNextScan or type(getgc) ~= "function" then return nil end
		audioNextScan = os.clock() + 5
		SoundFx = SoundFx or findModule("SoundFx", function(m)
			return type(m) == "table" and type(m.setBoostStyle) == "function" and type(m.boostBase) == "function"
		end)
		if not SoundFx then return nil end
		local found
		for _, obj in getgc(true) do
			if type(obj) == "table" and getmetatable(obj) == SoundFx then
				local sound = rawget(obj, "boost")
				if typeof(sound) == "Instance" and sound:IsA("Sound") and sound.Parent then
					if found then return nil end
					found = obj
				end
			end
		end
		audioTarget = found
		return found
	end

	local function setStyle(target, style)
		if target.boostStart then target.boostStart:Stop() end
		if target.boostEnd then target.boostEnd:Stop() end
		target:setBoostStyle(style)
	end

	local function syncBoostSound(style, team)
		-- rien à faire tant qu'aucun boost n'est choisi et qu'aucun son n'a été changé
		if not G.data.slots.boost and not next(audioTouched) then
			G.audioStatus = "Son du boost : équipé"
			return
		end
		local target = boostAudio()
		if not target then
			G.audioStatus = "Son du boost : en attente du son du jeu"
			return
		end
		if target.boostBase ~= SoundFx.boostBase(style) then
			audioTouched[target] = audioTouched[target] or {team = team}
			setStyle(target, style)
		end
		G.audioStatus = G.data.slots.boost and "Son du boost : synchronisé" or "Son du boost : équipé"
	end

	local function restoreBoostSound()
		for target, info in audioTouched do
			local sound = rawget(target, "boost")
			if sound and sound.Parent then pcall(setStyle, target, equippedBoost(info.team)) end
			audioTouched[target] = nil
		end
		G.audioStatus = "Son du boost : équipé"
	end

	-- Le jeu demande à MatchSession quelle explosion jouer pour chaque buteur
	function hookGoal()
		MatchSession = findModule("MatchSession", function(m) return type(m) == "table" and type(m.goalStyleOf) == "function" end)
		if not MatchSession then
			G.goalStatus = "Explosion de but : non disponible sur cette version du jeu"
			return
		end
		nativeGoalStyle = MatchSession.goalStyleOf
		goalWrapper = function(s, idx, ...)
			if alive and G.data.enabled and G.data.slots.goal and idx ~= nil then
				local own = s.own or (s.prediction and s.prediction.localIndex) or s.index or 1
				if idx == own then
					local entry = s.match.cars[own]
					local ok, look = pcall(G.look, entry.team == 1 and "orange" or "blue")
					if ok and look.goal then return look.goal end
				end
			end
			return nativeGoalStyle(s, idx, ...)
		end
		if pcall(function() MatchSession.goalStyleOf = goalWrapper end) then
			G.goalStatus = "Explosion de but : prête"
		else
			G.goalStatus = "Explosion de but : module protégé, impossible à changer"
		end
	end

	local function unhookGoal()
		if MatchSession and MatchSession.goalStyleOf == goalWrapper then
			pcall(function() MatchSession.goalStyleOf = nativeGoalStyle end)
		end
	end

	local function restoreView(view)
		local o = originals[view]
		if not o or not touched[view] then return end
		local s = session
		if view.folder and view.folder.Parent and s and s.match.cars[o.index] then
			view:rebuildCar(o.index, o.look)
			if view.ball and o.ball then view.ball:setArt(o.ball.art, o.ball.color) end
			if o.names and o.tag and o.tag.Parent == nil then view:setNames(o.names, o.localIndex, o.ownIndex) end
		end
		touched[view] = nil
	end

	local function applyNow(force)
		if not G.data.enabled then restoreBoostSound() end
		local s = findSession()
		if not s then
			G.status = "En attente d'une partie... (" .. scanInfo .. ")"
			return false
		end
		local view = s.view
		local idx = s.own or (s.prediction and s.prediction.localIndex) or s.index or 1
		local entry = s.match.cars[idx]
		if not G.data.enabled then
			restoreView(view)
			G.status = "Cosmétiques désactivés"
			return true
		end
		local rec = touched[view]
		if not force and rec and rec.revision == G.revision and rec.model == view.cars[idx] and rec.index == idx then
			pcall(syncBoostSound, rec.boost, rec.team)
			return true
		end
		local team = entry.team == 1 and "orange" or "blue"
		local look = G.look(team)
		local car = entry.car or entry
		local body, half = car.body, car.halfExtents
		if not originals[view] then
			local native = Loadout.look(nil, team)
			originals[view] = {
				index = idx, look = native, ball = native.ball, names = s.names,
				tag = view.tags and view.tags[idx], localIndex = view.localIndex, ownIndex = view.ownIndex,
			}
		end
		local tag = view.tags and view.tags[idx]
		view:rebuildCar(idx, look)
		if tag and s.names then view:setNames(s.names, view.localIndex, view.ownIndex) end
		if view.ball and look.ball then view.ball:setArt(look.ball.art, look.ball.color) end
		if car.body ~= body or car.halfExtents ~= half then
			restoreView(view)
			error("le changement visuel a modifié la physique, annulé")
		end
		touched[view] = {revision = G.revision, model = view.cars[idx], index = idx, boost = look.boost, team = team}
		pcall(syncBoostSound, look.boost, team)
		local carId = G.data.slots.car
		local item = carId and carId ~= "__none" and Items.get(carId) or nil
		G.status = "Cosmétiques actifs : " .. (item and item.name or "carrosserie équipée")
		return true
	end

	function G.apply(force)
		local ok, res = pcall(callGame, applyNow, force)
		if not ok then
			G.status = "Garage : " .. tostring(res)
			return false
		end
		return res
	end

	function G.changed()
		G.revision += 1
		G.persist()
		G.apply(true)
	end

	function G.select(slot, id)
		local c = G.catalog[slot]
		if not c or (id ~= "" and id ~= "__none" and not c.byId[id]) then return false end
		G.data.slots[slot] = (id ~= "" and id) or nil
		if id ~= "" then G.data.enabled = true end
		G.changed()
		return true
	end

	function G.setColor(key, color)
		G.data.colors[key] = color and color:ToHex() or nil
		if color then G.data.enabled = true end
		G.revision += 1
		G.pendingAt = os.clock() + 0.15
	end

	function G.setKit(part, n)
		G.data.kit[part] = n
		if n ~= nil then G.data.enabled = true end
		G.changed()
	end

	function G.setEnabled(on)
		G.data.enabled = on and true or false
		G.changed()
	end

	function G.reset()
		G.data.enabled = false
		G.data.slots, G.data.colors, G.data.kit = {}, {}, {}
		for view in touched do pcall(callGame, restoreView, view) end
		pcall(callGame, restoreBoostSound)
		G.changed()
	end

	function G.presetNames()
		local out = {}
		for name in G.data.presets do out[#out + 1] = name end
		table.sort(out)
		return out
	end

	function G.savePreset(name)
		name = tostring(name or ""):match("^%s*(.-)%s*$"):sub(1, 40)
		if name == "" then return false end
		G.data.presets[name] = clone({slots = G.data.slots, colors = G.data.colors, kit = G.data.kit})
		G.persist()
		return true
	end

	function G.loadPreset(name)
		local p = G.data.presets[name]
		if not p then return false end
		for _, key in {"slots", "colors", "kit"} do G.data[key] = clone(p[key] or {}) end
		G.data.enabled = true
		G.changed()
		return true
	end

	function G.deletePreset(name)
		if not G.data.presets[name] then return false end
		G.data.presets[name] = nil
		G.persist()
		return true
	end

	task.spawn(function()
		while alive do
			task.wait(0.5)
			if G.pendingAt and os.clock() >= G.pendingAt then
				G.pendingAt = nil
				G.persist()
			end
			if Items and (G.data.enabled or next(touched) or next(audioTouched)) and not G.pendingAt then G.apply(false) end
		end
	end)

	function G.unload()
		alive = false
		for view in touched do pcall(callGame, restoreView, view) end
		pcall(callGame, restoreBoostSound)
		unhookGoal()
	end

	return G
end

end

return (function(...)

local MODULES = ... or getgenv().NightlineModules
local VERSION = "1.6"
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

local WOLVOT_URLS = {
	"https://raw.githubusercontent.com/milkagamestudio-png/Turbo-soccer/refs/heads/main/wolvot-v1.part1.txt",
	"https://raw.githubusercontent.com/milkagamestudio-png/Turbo-soccer/refs/heads/main/wolvot-v1.part2.txt",
}
local RIPPLE_URL = "https://raw.githubusercontent.com/milkagamestudio-png/Turbo-soccer/refs/heads/main/ripple-v1.txt"
local SCRIPT_URL = ""
local function weights(name)
	if DEV then return readfile("Nightline/build/" .. name .. "_weights.txt") end
	local path = "Nightline/cache/" .. name .. "-v1.txt"
	if isfile(path) then return readfile(path) end
	if name == "wolvot" then
		assert(WOLVOT_URLS[1] ~= "" and WOLVOT_URLS[2] ~= "", "Wolvot: mets wolvot-v1.txt dans workspace/Nightline/cache/ ou renseigne WOLVOT_URLS au debut du script")
		local data = game:HttpGet(WOLVOT_URLS[1]) .. game:HttpGet(WOLVOT_URLS[2])
		assert(#data > 40000000, "Wolvot: telechargement incomplet, verifie les deux liens de WOLVOT_URLS")
		writefile(path, data)
		return data
	end
	if name == "ripple" then
		assert(RIPPLE_URL ~= "", "Ripple: mets ripple-v1.txt dans workspace/Nightline/cache/ ou renseigne RIPPLE_URL au debut du script")
		local data = game:HttpGet(RIPPLE_URL)
		assert(#data > 1000000, "Ripple: telechargement impossible, verifie RIPPLE_URL")
		writefile(path, data)
		return data
	end

	local PARTS = {flyguy = 3}
	local data
	if PARTS[name] then
		local chunks = {}
		for i = 1, PARTS[name] do
			chunks[i] = game:HttpGet(("%s/research/turbo-soccer/%s-v1.part%d.txt"):format(SITE, name, i))
		end
		data = table.concat(chunks)
	else
		data = game:HttpGet(SITE .. "/research/turbo-soccer/" .. name .. "-v1.txt")
	end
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
local Chaser = module("chaser")()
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

local Necto, Fly, Wolvot, Milka, Ripple
local Common = module("common")()
local Lessons = module("lessons")()
local Recorder = module("recorder")()(Common)
local BRAINS = {}
local BRAIN_NAMES = {"Milka", "DeadCar", "Student", "Mirror", "SSL", "flyguy", "Nexto", "Necto", "Ripple", "Ball chaser (scripted)"}
local function brain(name)
	if BRAINS[name] then return BRAINS[name] end
	if name == "Nexto" then
		say("Loading Nexto (first time downloads 2.4 MB)...")
		Nexto.load(weights("nexto"))
		BRAINS.Nexto = Nexto
	elseif name == "flyguy" then
		say("Loading flyguy (first time downloads 35 MB, then it is cached)...")
		Fly = Fly or module("flyguy")()(Nexto)
		Fly.load(weights("flyguy"))
		BRAINS.flyguy = Fly
	elseif name == "Necto" then
		say("Loading Necto...")
		Necto = Necto or module("necto")()(Nexto)
		Necto.load(weights("necto"))
		BRAINS.Necto = Necto
	elseif name == "Ripple" then
		say("Loading Ripple (first time downloads 5.6 MB)...")
		Ripple = Ripple or module("ripple")()(Nexto)
		Ripple.load(weights("ripple"))
		Ripple.pathProvider = pathFor
		Ripple.trackActions = Toggles.RippleMemory.Value
		BRAINS.Ripple = Ripple
	elseif name == "Wolvot" then
		say("Loading Wolvot (first time downloads 40 MB)...")
		Wolvot = Wolvot or module("wolvot")()(Nexto)
		Wolvot.load(weights("wolvot"))
		Wolvot.flipFix = Toggles.WolvotFlip.Value
		BRAINS.Wolvot = Wolvot
	elseif name == "DeadCar" then
		brain("Nexto")
		BRAINS.DeadCar = module("deadcar")()(Nexto)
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
	elseif name == "Milka" then
		Milka = Milka or module("milka")()(Nexto)
		brain("Nexto")
		local ok, res = pcall(brain, "Wolvot")
		if ok then Milka.wolvot = res else say("Milka: Wolvot not loaded, Nexto flies alone (" .. tostring(res) .. ")") end
		Milka.airOn, Milka.height = Toggles.MilkaAir.Value, Options.MilkaHeight.Value
		BRAINS.Milka = Milka
	else
		BRAINS[name] = Chaser
	end
	return BRAINS[name]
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

-- ===== Onglet Skin Changer : créé en premier, pour qu'il apparaisse même si la suite échoue =====
do
	local tab = Window:AddTab("Skin Changer", "tag")
	local main = tab:AddGroupbox({Name = "Cosmétiques", Side = "Left"})
	main:AddLabel("Visible seulement par toi : rien ne change pour les autres joueurs ni pour la physique.", true)
	local statusLabel = main:AddLabel("Chargement des cosmétiques du jeu...", true)

	local function build()
	local Garage = module("garage")()()
	local okInit, initOk, initMsg = pcall(Garage.init)
	if setthreadidentity then pcall(setthreadidentity, 8) end
	statusLabel:SetText(Garage.status)

	if not okInit or not initOk then
		statusLabel:SetText(tostring(okInit and initMsg or initOk))
		App.stopGarage = function() pcall(Garage.unload) end
	else
		local refreshing = false
		local KIT_NAMES = {spoiler = "Aileron", hood = "Capot", splitter = "Splitter", skirts = "Bas de caisse", diffuser = "Diffuseur", exhaust = "Échappement", roof = "Toit"}

		local function kitLabel(part)
			local n = Garage.data.kit[part]
			if n == nil then return "Équipé" end
			return n == 0 and "Off" or tostring(n)
		end
		local function slotLabel(slot)
			local c, id = Garage.catalog[slot], Garage.data.slots[slot]
			if id == "__none" then return "Aucun" end
			return c.byId[id] or "Équipé"
		end
		local function hexColor(hex, fallback)
			if type(hex) == "string" and hex:match("^%x%x%x%x%x%x$") then return Color3.fromHex(hex) end
			return fallback
		end
		local nativePaint, nativeAccent = Garage.nativeColors()
		nativePaint, nativeAccent = nativePaint or Color3.new(1, 1, 1), nativeAccent or Color3.new(1, 1, 1)

		main:AddToggle("GarageOn", {Text = "Activer les cosmétiques", Default = Garage.data.enabled})
		for _, s in Garage.SLOTS do
			local slot = s[1]
			main:AddDropdown("Garage_" .. slot, {Text = s[2], Values = Garage.catalog[slot].options, Default = slotLabel(slot)})
		end
		main:AddColorPicker("GaragePaint", {Text = "Couleur de la carrosserie", Default = hexColor(Garage.data.colors.paint, nativePaint)})
		main:AddColorPicker("GarageAccent", {Text = "Couleur d'accent", Default = hexColor(Garage.data.colors.accent, nativeAccent)})
		main:AddButton({Text = "Utiliser les couleurs équipées", Func = function()
			Garage.data.colors = {}
			Garage.changed()
			refreshing = true
			Options.GaragePaint:Set(nativePaint, true)
			Options.GarageAccent:Set(nativeAccent, true)
			refreshing = false
		end})

		local kit = tab:AddGroupbox({Name = "Kit carrosserie", Side = "Right"})
		for _, part in Garage.KIT do
			kit:AddDropdown("GarageKit_" .. part, {Text = KIT_NAMES[part] or part, Values = {"Équipé", "Off", "1", "2", "3"}, Default = kitLabel(part)})
		end

		local fx = tab:AddGroupbox({Name = "Son et but", Side = "Right"})
		fx:AddLabel("Le son du boost et l'explosion de but suivent les choix « Boost » et « Explosion de but ».", true)
		local audioLabel = fx:AddLabel(Garage.audioStatus, true)
		local goalLabel = fx:AddLabel(Garage.goalStatus, true)

		local pre = tab:AddGroupbox({Name = "Presets", Side = "Right"})
		pre:AddInput("GaragePresetName", {Text = "Nom du preset", Default = "Mon preset", Placeholder = "Nom à sauver ou charger"})
		pre:AddDropdown("GaragePresets", {Text = "Presets sauvés", Values = Garage.presetNames()})

		local function refreshUI()
			refreshing = true
			Toggles.GarageOn:SetValue(Garage.data.enabled)
			for _, s in Garage.SLOTS do Options["Garage_" .. s[1]]:SetValue(slotLabel(s[1])) end
			for _, part in Garage.KIT do Options["GarageKit_" .. part]:SetValue(kitLabel(part)) end
			Options.GaragePaint:Set(hexColor(Garage.data.colors.paint, nativePaint), true)
			Options.GarageAccent:Set(hexColor(Garage.data.colors.accent, nativeAccent), true)
			Options.GaragePresets:SetValues(Garage.presetNames())
			refreshing = false
		end

		Toggles.GarageOn:OnChanged(function(on)
			if refreshing then return end
			Garage.setEnabled(on)
		end)
		for _, s in Garage.SLOTS do
			local slot = s[1]
			Options["Garage_" .. slot]:OnChanged(function()
				if refreshing then return end
				local label = Options["Garage_" .. slot].Value
				local id = label and Garage.catalog[slot].byLabel[label]
				if id ~= nil then Garage.select(slot, id) end
			end)
		end
		for _, part in Garage.KIT do
			Options["GarageKit_" .. part]:OnChanged(function()
				if refreshing then return end
				local v = Options["GarageKit_" .. part].Value
				if v == "Équipé" then Garage.setKit(part, nil) elseif v == "Off" then Garage.setKit(part, 0) elseif tonumber(v) then Garage.setKit(part, tonumber(v)) end
			end)
		end
		Options.GaragePaint:OnChanged(function()
			if not refreshing then Garage.setColor("paint", Options.GaragePaint.Value) end
		end)
		Options.GarageAccent:OnChanged(function()
			if not refreshing then Garage.setColor("accent", Options.GarageAccent.Value) end
		end)
		Options.GaragePresets:OnChanged(function()
			local v = Options.GaragePresets.Value
			if v and not refreshing then Options.GaragePresetName:SetValue(v) end
		end)

		pre:AddButton({Text = "Sauver le preset", Func = function()
			if Garage.savePreset(Options.GaragePresetName.Value) then
				refreshUI()
				say("Preset sauvé : " .. Options.GaragePresetName.Value)
			else
				say("Donne un nom au preset")
			end
		end})
		pre:AddButton({Text = "Charger le preset", Func = function()
			if Garage.loadPreset(Options.GaragePresetName.Value) then
				refreshUI()
			else
				say("Aucun preset nommé « " .. Options.GaragePresetName.Value .. " »")
			end
		end})
		pre:AddButton({Text = "Supprimer le preset", Func = function()
			if Garage.deletePreset(Options.GaragePresetName.Value) then
				refreshUI()
				say("Preset supprimé")
			end
		end})
		pre:AddButton({Text = "Tout réinitialiser", Func = function()
			Garage.reset()
			refreshUI()
			say("Cosmétiques réinitialisés")
		end})

		local shown = true
		task.spawn(function()
			while shown do
				task.wait(0.5)
				-- l'interrupteur suit l'état réel
				if Toggles.GarageOn.Value ~= Garage.data.enabled then
					refreshing = true
					Toggles.GarageOn:SetValue(Garage.data.enabled)
					refreshing = false
				end
				statusLabel:SetText(Garage.status)
				audioLabel:SetText(Garage.audioStatus)
				goalLabel:SetText(Garage.goalStatus)
			end
		end)
		App.stopGarage = function()
			shown = false
			pcall(Garage.unload)
		end
	end
	end

	task.spawn(function()
		local ok, err = xpcall(build, debug.traceback)
		if not ok then
			warn("[Milka] skin changer: " .. tostring(err))
			statusLabel:SetText("Erreur : " .. tostring(err))
		end
	end)
end

local drive = Tabs.Drive:AddGroupbox({Name = "AI driver", Side = "Left"})
drive:AddLabel("Pick an AI and let it drive in a supported physics world.", true)
local driveToggle = drive:AddToggle("AIDrive", {Text = "Let the AI drive", Default = false})
drive:AddLabel("Shortcut"):AddKeyPicker("AIDriveKey", {Default = "F", Mode = "Toggle", SyncToggleState = true, Text = "Let the AI drive"})
drive:AddDropdown("Brain", {Text = "AI", Values = BRAIN_NAMES, Default = "Milka", Multi = false,
	Tooltip = "flyguy: a network wired like a fruit fly brain, the strongest here. Nexto and Necto: famous Rocket League bots. Ball chaser: hand-written, for comparison."})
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
think:AddLabel("Nexto and Necto use attention: before every decision they score each object on the field (you, the ball, all 34 boost pads) and mostly look at the top few.", true)

local perf = Tabs.Drive:AddGroupbox({Name = "Speed", Side = "Right"})
perf:AddSlider("Budget", {Text = "Work per frame", Default = 8, Min = 2, Max = 40, Rounding = 0, Suffix = " ms",
	Tooltip = "The least work done per frame. Each Nexto decision is about 13 ms of Luau (Necto 10). It is split across frames so the game stays smooth."})
perf:AddToggle("AutoBudget", {Text = "On-time reactions", Default = true,
	Tooltip = "Spends more of each frame when needed so every decision is ready within 1/15 s, the reaction time the AIs were trained with. Late decisions are why they get faked and miss aerials. Costs some FPS on slow PCs."})
perf:AddToggle("Kickoffs", {Text = "Nexto speed-flip kickoffs (matches)", Default = true,
	Tooltip = "Nexto's own scripted kickoff from its RLBot version."})
perf:AddToggle("Lockstep", {Text = "Wait for the AI (slow motion)", Default = true,
	Tooltip = "The game pauses until each decision is ready, so the AI plays exactly as it was trained. flyguy needs this: at full speed it only gets a quarter of its decisions in and plays badly."})
perf:AddToggle("MilkaAir", {Text = "Milka: Wolvot in the air", Default = true,
	Tooltip = "Milka drives like Nexto and hands the controls to Wolvot for aerials. Off = pure Nexto."})
perf:AddSlider("MilkaHeight", {Text = "Milka: aerial height", Default = 550, Min = 300, Max = 1200, Rounding = 0, Suffix = " uu",
	Tooltip = "Wolvot takes over when the ball is higher than this and close. Raise it to use Wolvot less."})
perf:AddToggle("WolvotFlip", {Text = "Wolvot: flip pitch fix", Default = false,
	Tooltip = "Wolvot's own bot flips the pitch of ground jumps that have a flip direction. Only try it if Wolvot's flips look backwards."})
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
	if BRAINS.Wolvot then BRAINS.Wolvot.flipFix = Toggles.WolvotFlip.Value end
	if BRAINS.Milka then BRAINS.Milka.airOn, BRAINS.Milka.height = Toggles.MilkaAir.Value, Options.MilkaHeight.Value end
	if BRAINS.SSL then BRAINS.SSL.flick, BRAINS.SSL.flipReset, BRAINS.SSL.dribble = Toggles.SSLFlick.Value, Toggles.SSLReset.Value, Toggles.SSLDribble.Value end
	if BRAINS.Ripple then BRAINS.Ripple.trackActions = Toggles.RippleMemory.Value end
	assistOpts.autoFlip, assistOpts.flipRange, assistOpts.autoRecover = Toggles.AutoFlip.Value, Options.FlipRange.Value, Toggles.AutoRecover.Value
	D.assist = (assistOpts.autoFlip or assistOpts.autoRecover) and assistDrive or nil
	D.assistWanted = assistOpts.autoFlip or assistOpts.autoRecover or Toggles.BallPath.Value or Toggles.BoostESP.Value or App.extraWanted
	if D.assistWanted and not D.world() then task.spawn(function() pcall(D.attach) end) end
end
for _, k in {"Lockstep", "AutoBudget", "Kickoffs", "WolvotFlip", "MilkaAir", "RippleMemory", "AutoFlip", "AutoRecover", "BallPath", "BoostESP", "SSLFlick", "SSLReset", "SSLDribble"} do Toggles[k]:OnChanged(applyOptions) end
for _, k in {"Randomness", "Side", "Budget", "MilkaHeight", "FlipRange"} do Options[k]:OnChanged(applyOptions) end
applyOptions()

Options.Brain:OnChanged(function(v)
	local ok, b = pcall(brain, v)
	if not ok then say("Could not load " .. tostring(v) .. ": " .. tostring(b)) return end
	D.setBrain(b)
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
		D.setBrain(b)
	end
	local ok, why = D.setOn(true)
	if not ok then say(why) task.defer(function() Toggles.AIDrive:SetValue(false) end) end
end)

-- ===== Onglet Enregistrement et mode Trainer =====
do
	local UIS = game:GetService("UserInputService")
	local tab = Window:AddTab("Record", "video")

	local rec = tab:AddGroupbox({Name = "Voiture d'en face", Side = "Left"})
	rec:AddLabel("Enregistre ses mouvements dans workspace/Nightline/recordings.", true)
	rec:AddToggle("RecordOpp", {Text = "Enregistrer l'adversaire", Default = false})
	local recLabel = rec:AddLabel("Arret", true)

	local train = tab:AddGroupbox({Name = "Trainer", Side = "Right"})
	train:AddLabel("Affiche un bouton SAVE ACTION en jeu (touche G). Les actions sauvees servent au bot Student.", true)
	train:AddToggle("Trainer", {Text = "Mode Trainer", Default = false})
	train:AddSlider("LessonSeconds", {Text = "Duree sauvee", Default = 3, Min = 1, Max = 8, Rounding = 1, Suffix = " s"})
	train:AddSlider("StudentLimit", {Text = "Student : tolerance", Default = 60, Min = 20, Max = 150, Rounding = 0,
		Tooltip = "Bas = il ne rejoue une lecon que dans une situation tres proche. Haut = plus souvent, mais moins a propos."})
	local lessonLabel = train:AddLabel("-", true)

	local ok, err = pcall(Lessons.load)
	if not ok then warn("[Milka] lecons: " .. tostring(err)) end
	local function showCount() lessonLabel:SetText(("Lecons en memoire : %d"):format(#Lessons.clips)) end
	showCount()

	local gui, button
	local function saveAction()
		if not Toggles.Trainer.Value then return end
		local who = (D.on and D.brain) and D.brain.Name or "joueur"
		local done, info = Lessons.save(who)
		say(done and ("Action sauvee (" .. who .. ")") or info)
		showCount()
		if button and done then
			button.Text = "SAUVE !"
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

	train:AddButton({Text = "Annuler la derniere lecon", Func = function()
		say(Lessons.undo() and "Derniere lecon supprimee" or "Aucune lecon")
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
			say(("Enregistrement : %d images, %d fichier(s)"):format(Recorder.total, Recorder.files))
			recLabel:SetText("Arret")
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
	end)

	local shownAt = 0
	local recConn = RunService.Heartbeat:Connect(function()
		if not Recorder.on then return end
		local good, why = pcall(Recorder.sample, D.world())
		if not good then Recorder.lastError = tostring(why) end
		if os.clock() - shownAt > 0.5 then
			shownAt = os.clock()
			if Recorder.lastError then
				recLabel:SetText("Erreur : " .. Recorder.lastError)
			elseif Recorder.total == 0 then
				recLabel:SetText("En attente d'un adversaire...")
			else
				recLabel:SetText(("%d images, %d s, %d fichier(s) ecrit(s)"):format(Recorder.total, Recorder.total // 30, Recorder.files))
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
local landing = hasDrawing and Drawing.new("Circle") or nil
if landing then landing.Thickness, landing.NumSides, landing.Filled = 2, 24, false end
local function worldToScreen(v)
	local pos = (okU and Units and Units.pos) and Units.pos(v) or studs(v)
	local s, on = workspace.CurrentCamera:WorldToViewportPoint(pos)
	return Vector2.new(s.X, s.Y), on and s.Z > 0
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
			elseif res.firing then
				lookLabel:SetText(("Fly neurons firing: %d of 102,367 (%d connections used)"):format(res.firing, res.steps or 0))
			else
				lookLabel:SetText("Looking at: (this AI has no attention, it is hand-written)")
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

function App.unload()
	alive = false
	if App.stopRecordTab then pcall(App.stopRecordTab) end
	if App.stopGarage then pcall(App.stopGarage) end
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

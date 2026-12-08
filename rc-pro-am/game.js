// R.C. PRO-AM — Authentic NES Isometric Racing Engine
(function (global) {
  'use strict';

  const { ISO_X, ISO_Y, worldToIso, TRACK_DEFS, Track } = global.RCTracks;

  const CANVAS_W = 480;
  const CANVAS_H = 360;
  const TOP_HUD_H = 34;
  const BOT_HUD_H = 48;
  const VIEW_H = CANVAS_H - TOP_HUD_H - BOT_HUD_H; // 278px isometric viewport

  const FONT_MAIN = '"Press Start 2P", monospace';
  const BONUS_WORD = ['P', 'R', 'O', 'A', 'M'];
  const VEHICLE_NAMES = ['RC TRUCK', '4-WHEELER', 'SUPER RACER'];
  const CAR_NAMES = ['PLAYER', 'BLUE', 'YELLOW', 'VIPER'];
  const CAR_COLORS = ['#f03018', '#2878ff', '#fcd018', '#c848f8'];
  const PLACE_STR = ['1ST', '2ND', '3RD', '4TH'];

  // Sprite indices in assets/items.png (4x4 grid of 64x64)
  const ITEM_SPRITE = {
    turbo: [0, 0],
    tires: [1, 0],
    speed: [2, 0],
    rollcage: [3, 0],
    missile: [0, 1],
    bomb: [1, 1],
    ammo: [2, 1],
    star: [3, 1],
    oil: [0, 2],
    water: [1, 2],
    zipper: [2, 2],
    barrier: [3, 2],
    explode1: [0, 3],
    explode2: [1, 3],
    trophyGold: [2, 3],
    trophySilver: [3, 3],
  };

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function normAngle(a) {
    while (a > Math.PI) a -= Math.PI * 2;
    while (a < -Math.PI) a += Math.PI * 2;
    return a;
  }

  function formatTime(sec) {
    const s = Math.max(0, sec);
    const m = Math.floor(s / 60);
    const rem = s - m * 60;
    const whole = Math.floor(rem);
    const hun = Math.floor((rem - whole) * 100);
    return `${m}:${String(whole).padStart(2, '0')}.${String(hun).padStart(2, '0')}`;
  }

  class RCProAmGame {
    constructor() {
      this.canvas = document.getElementById('game');
      this.ctx = this.canvas.getContext('2d');
      this.ctx.imageSmoothingEnabled = false;

      this.audio = new global.NESAudio();

      // Assets
      this.assets = { vehicles: null, items: null, title: null };
      this.assetsLoaded = false;

      // Input state
      this.keys = {};
      this.steerMode = 'rc'; // 'rc' (classic tank/RC) or 'dir' (screen-directional)
      this.paused = false;

      // Game State Machine: LOADING | TITLE | TRACK_SELECT | COUNTDOWN | RACING | RACE_RESULT | GAME_OVER | CHAMPION
      this.state = 'LOADING';
      this.menuIdx = 0;
      this.selectedTrackIdx = 0;

      // Campaign progression (persists across races)
      this.resetCampaign();

      // Current race runtime state
      this.track = null;
      this.cars = [];
      this.hazards = [];
      this.pickups = [];
      this.projectiles = [];
      this.particles = [];
      this.skids = [];
      this.popups = [];
      this.camera = { x: 0, y: 0 };
      this.shakeTimer = 0;
      this.shakeMag = 0;
      this.countdownTimer = 0;
      this.countdownStep = 4;
      this.raceTime = 0;
      this.finishOrder = [];
      this.resultTimer = 0;
      this.lastPlace = 1;
      this.lastScoreGain = 0;
      this.upgradedThisRace = false;

      // Timing
      this.animTime = 0;
      this.lastFrame = performance.now();
      this.fps = 60;

      this._bindUI();
      this._loadAssets();
      this._exposeDebug();
      requestAnimationFrame((t) => this._loop(t));
    }

    resetCampaign() {
      this.trackIdx = 0;
      this.score = 0;
      this.continues = 3;
      this.trophies = []; // { trackId, place }
      this.playerStats = {
        turbo: 1, // 0..5
        tires: 1, // 0..5
        speed: 1, // 0..5
        tier: 0,  // 0: Truck, 1: 4-Wheeler, 2: Super Racer
        weapon: 'missile', // 'missile' | 'bomb'
        ammo: 4,
        letters: [false, false, false, false, false], // P R O A M
      };
    }

    _loadAssets() {
      const loadImg = (src) =>
        new Promise((resolve, reject) => {
          const img = new Image();
          img.onload = () => resolve(img);
          img.onerror = () => reject(new Error('Failed to load ' + src));
          img.src = src;
        });

      Promise.all([
        loadImg('assets/vehicles.png'),
        loadImg('assets/items.png'),
        loadImg('assets/title-art.png'),
      ])
        .then(([vehicles, items, title]) => {
          this.assets.vehicles = vehicles;
          this.assets.items = items;
          this.assets.title = title;
          this.assetsLoaded = true;
          this.state = 'TITLE';
        })
        .catch((err) => {
          console.error(err);
          this.loadError = err.message;
        });
    }

    _bindUI() {
      const unlockAudio = () => {
        this.audio.init();
        if (this.state === 'TITLE') this.audio.startTitleMusic();
      };

      global.addEventListener('keydown', (e) => {
        const prevent = ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space', ' '];
        if (prevent.includes(e.code) || prevent.includes(e.key)) {
          e.preventDefault();
        }
        unlockAudio();

        const alreadyDown = !!this.keys[e.code];
        this.keys[e.code] = true;
        if (!alreadyDown) {
          this._onKeyDown(e.code);
        }
      });

      global.addEventListener('keyup', (e) => {
        this.keys[e.code] = false;
      });

      // Top bar buttons
      const btnSteer = document.getElementById('btn-steer');
      const btnCrt = document.getElementById('btn-crt');
      const btnMute = document.getElementById('btn-mute');
      const screenWrap = document.getElementById('screen-wrap');

      const syncSteerBtn = () => {
        btnSteer.textContent = this.steerMode === 'rc' ? 'STEER: RC' : 'STEER: DIR';
        btnSteer.classList.toggle('active', this.steerMode === 'dir');
      };

      btnSteer.addEventListener('click', () => {
        unlockAudio();
        this.steerMode = this.steerMode === 'rc' ? 'dir' : 'rc';
        syncSteerBtn();
        this.audio.playMenuSelect();
        btnSteer.blur();
      });

      btnCrt.addEventListener('click', () => {
        const on = screenWrap.classList.toggle('crt-on');
        btnCrt.textContent = on ? 'CRT: ON' : 'CRT: OFF';
        btnCrt.classList.toggle('active', on);
        btnCrt.blur();
      });

      btnMute.addEventListener('click', () => {
        unlockAudio();
        const muted = this.audio.toggleMute();
        btnMute.textContent = muted ? 'SFX: OFF' : 'SFX: ON';
        btnMute.classList.toggle('active', !muted);
        btnMute.blur();
      });
      btnMute.classList.add('active');

      // Click canvas to advance title / results
      this.canvas.addEventListener('pointerdown', () => {
        unlockAudio();
        if (this.state === 'TITLE') {
          this._activateTitleMenu();
        } else if (this.state === 'RACE_RESULT' && this.resultTimer > 0.6) {
          this._advanceFromResult();
        } else if (this.state === 'GAME_OVER' || this.state === 'CHAMPION') {
          this.audio.playMenuSelect();
          this.state = 'TITLE';
          this.audio.startTitleMusic();
        }
      });

      // Touch controls
      document.querySelectorAll('.touch-btn').forEach((btn) => {
        const code = btn.dataset.key;
        const down = (e) => {
          e.preventDefault();
          unlockAudio();
          btn.classList.add('pressed');
          if (!this.keys[code]) this._onKeyDown(code);
          this.keys[code] = true;
        };
        const up = (e) => {
          e.preventDefault();
          btn.classList.remove('pressed');
          this.keys[code] = false;
        };
        btn.addEventListener('pointerdown', down);
        btn.addEventListener('pointerup', up);
        btn.addEventListener('pointercancel', up);
        btn.addEventListener('pointerleave', up);
      });
    }

    _onKeyDown(code) {
      if (code === 'KeyM') {
        const muted = this.audio.toggleMute();
        const btnMute = document.getElementById('btn-mute');
        btnMute.textContent = muted ? 'SFX: OFF' : 'SFX: ON';
        btnMute.classList.toggle('active', !muted);
        return;
      }
      if (code === 'KeyV') {
        const screenWrap = document.getElementById('screen-wrap');
        const btnCrt = document.getElementById('btn-crt');
        const on = screenWrap.classList.toggle('crt-on');
        btnCrt.textContent = on ? 'CRT: ON' : 'CRT: OFF';
        btnCrt.classList.toggle('active', on);
        return;
      }
      if (code === 'KeyC') {
        this.steerMode = this.steerMode === 'rc' ? 'dir' : 'rc';
        const btnSteer = document.getElementById('btn-steer');
        btnSteer.textContent = this.steerMode === 'rc' ? 'STEER: RC' : 'STEER: DIR';
        btnSteer.classList.toggle('active', this.steerMode === 'dir');
        this.audio.playMenuSelect();
        return;
      }

      if (this.state === 'TITLE') {
        if (code === 'ArrowUp' || code === 'KeyW') {
          this.menuIdx = (this.menuIdx + 1) % 2;
          this.audio.playMenuSelect();
        } else if (code === 'ArrowDown' || code === 'KeyS') {
          this.menuIdx = (this.menuIdx + 1) % 2;
          this.audio.playMenuSelect();
        } else if (code === 'Enter' || code === 'Space' || code === 'KeyZ') {
          this._activateTitleMenu();
        }
        return;
      }

      if (this.state === 'TRACK_SELECT') {
        if (code === 'ArrowUp' || code === 'KeyW') {
          this.selectedTrackIdx = (this.selectedTrackIdx + TRACK_DEFS.length - 1) % TRACK_DEFS.length;
          this.audio.playMenuSelect();
        } else if (code === 'ArrowDown' || code === 'KeyS') {
          this.selectedTrackIdx = (this.selectedTrackIdx + 1) % TRACK_DEFS.length;
          this.audio.playMenuSelect();
        } else if (code === 'Escape' || code === 'Backspace') {
          this.state = 'TITLE';
          this.audio.playMenuSelect();
        } else if (code === 'Enter' || code === 'Space' || code === 'KeyZ') {
          this.resetCampaign();
          this.trackIdx = this.selectedTrackIdx;
          // Give slight baseline upgrades if jumping straight into later tracks
          const bonus = Math.min(3, Math.floor(this.selectedTrackIdx / 2));
          this.playerStats.turbo = Math.min(5, 1 + bonus);
          this.playerStats.tires = Math.min(5, 1 + bonus);
          this.playerStats.speed = Math.min(5, 1 + bonus);
          this.playerStats.tier = this.selectedTrackIdx >= 5 ? 2 : this.selectedTrackIdx >= 2 ? 1 : 0;
          this.startRace(this.trackIdx);
        }
        return;
      }

      if (this.state === 'RACING') {
        if (code === 'KeyP' || code === 'Escape') {
          this.paused = !this.paused;
          this.audio.playMenuSelect();
          if (this.paused) this.audio.updateEngine(0, false, false, false);
          return;
        }
        if (!this.paused && (code === 'Space' || code === 'KeyX' || code === 'ShiftLeft' || code === 'ShiftRight')) {
          this._firePlayerWeapon();
        }
        return;
      }

      if (this.state === 'RACE_RESULT') {
        if (this.resultTimer > 0.5 && (code === 'Enter' || code === 'Space' || code === 'KeyZ')) {
          this._advanceFromResult();
        }
        return;
      }

      if (this.state === 'GAME_OVER' || this.state === 'CHAMPION') {
        if (code === 'Enter' || code === 'Space' || code === 'KeyZ') {
          this.audio.playMenuSelect();
          this.state = 'TITLE';
          this.audio.startTitleMusic();
        }
      }
    }

    _activateTitleMenu() {
      this.audio.playMenuSelect();
      if (this.menuIdx === 0) {
        this.resetCampaign();
        this.startRace(0);
      } else {
        this.state = 'TRACK_SELECT';
      }
    }

    startRace(idx) {
      this.audio.stopTitleMusic();
      this.paused = false;
      this.trackIdx = idx;
      const def = TRACK_DEFS[idx % TRACK_DEFS.length];
      this.track = new Track(def);

      // Ensure player always starts with at least 3 ammo
      if (this.playerStats.ammo < 3) this.playerStats.ammo = 3;

      this.projectiles = [];
      this.particles = [];
      this.skids = [];
      this.popups = [];
      this.finishOrder = [];
      this.raceTime = 0;
      this.upgradedThisRace = false;

      // Spawn 4 RC cars on the starting grid behind the checkered line
      this.cars = [];
      const gridLayout = [
        { back: -44, u: -0.45, palette: 0, isPlayer: true, skill: 1.0, laneBias: 0 },
        { back: -44, u: 0.45, palette: 1, isPlayer: false, skill: 0.96, laneBias: 0.28 },
        { back: -86, u: -0.45, palette: 2, isPlayer: false, skill: 1.03, laneBias: -0.22 }, // Famous fast yellow rival!
        { back: -86, u: 0.45, palette: 3, isPlayer: false, skill: 0.99, laneBias: 0.05 },
      ];

      const startHeading = this.track.sampleAtT(0.02, 0).angle;
      gridLayout.forEach((g, i) => {
        const sp = this.track.sampleAtT(1 + g.back / this.track.totalLength, g.u);
        const tier = g.isPlayer ? this.playerStats.tier : Math.min(2, Math.floor(idx / 3));
        this.cars.push({
          id: i,
          name: CAR_NAMES[i],
          color: CAR_COLORS[i],
          palette: g.palette,
          tier,
          isPlayer: g.isPlayer,
          x: sp.x,
          y: sp.y,
          vx: 0,
          vy: 0,
          angle: startHeading,
          visualSpin: 0,
          speed: 0,
          // Race progression
          lap: 0,
          nextQuad: 0,
          trackT: sp.t,
          progress: sp.t - 1.0, // slightly negative before crossing start line for lap 1
          finished: false,
          finishTime: 0,
          place: i + 1,
          // Status timers
          boostTimer: 0,
          spinTimer: 0,
          spinImmune: 0,
          rollCageTimer: 0,
          stunTimer: 0,
          waterSlow: 0,
          flashTimer: 0,
          // AI state
          aiSkill: g.skill,
          aiLane: g.laneBias,
          aiLaneTimer: 1.5 + i * 0.7,
          aiFireCooldown: 4.5 + i * 2.0,
        });
      });

      // Instantiate hazards from track def
      this.hazards = def.hazards.map((h) => {
        const sp = this.track.sampleAtT(h.t, h.u);
        return {
          type: h.type,
          x: sp.x,
          y: sp.y,
          angle: sp.angle,
          t: h.t,
          u: h.u,
          alive: true,
          radius: h.type === 'zipper' ? 28 : h.type === 'barrier' ? 18 : 22,
        };
      });

      // Instantiate pickups from track def
      this.pickups = def.pickups.map((p) => {
        const sp = this.track.sampleAtT(p.t, p.u);
        return {
          type: p.type,
          x: sp.x,
          y: sp.y,
          t: p.t,
          u: p.u,
          active: true,
          respawnTimer: 0,
          bobPhase: p.t * 20,
        };
      });

      // Snap camera onto player immediately
      const p0 = worldToIso(this.cars[0].x, this.cars[0].y);
      this.camera.x = p0.x;
      this.camera.y = p0.y;

      this.state = 'COUNTDOWN';
      this.countdownTimer = 2.6;
      this.countdownStep = 4;
    }

    _nextNeededLetterIdx() {
      return this.playerStats.letters.findIndex((got) => !got);
    }

    _firePlayerWeapon() {
      const car = this.cars[0];
      if (!car || car.finished || car.spinTimer > 0 || car.stunTimer > 0) return;
      if (this.playerStats.ammo <= 0) {
        this.audio.playBump();
        return;
      }
      this.playerStats.ammo--;
      const wep = this.playerStats.weapon;

      if (wep === 'missile') {
        this.audio.playMissile();
        const speed = 640;
        this.projectiles.push({
          type: 'missile',
          ownerId: car.id,
          x: car.x + Math.cos(car.angle) * 26,
          y: car.y + Math.sin(car.angle) * 26,
          angle: car.angle,
          speed,
          life: 1.8,
        });
      } else {
        this.audio.playBombDrop();
        this.projectiles.push({
          type: 'bomb',
          ownerId: car.id,
          x: car.x - Math.cos(car.angle) * 26,
          y: car.y - Math.sin(car.angle) * 26,
          armTimer: 0.32,
          life: 12.0,
        });
      }
    }

    _fireAIMissile(car) {
      this.projectiles.push({
        type: 'missile',
        ownerId: car.id,
        x: car.x + Math.cos(car.angle) * 26,
        y: car.y + Math.sin(car.angle) * 26,
        angle: car.angle,
        speed: 520,
        life: 1.5,
      });
      this.audio.playMissile();
    }

    _spawnExplosion(wx, wy, big = true) {
      this.audio.playExplosion();
      this.shakeTimer = big ? 0.28 : 0.14;
      this.shakeMag = big ? 5 : 2.5;
      this.particles.push({
        kind: 'explosion',
        x: wx,
        y: wy,
        age: 0,
        maxAge: 0.42,
        scale: big ? 1.0 : 0.7,
      });
      for (let i = 0; i < (big ? 12 : 6); i++) {
        const a = Math.random() * Math.PI * 2;
        const sp = 50 + Math.random() * 140;
        this.particles.push({
          kind: 'spark',
          x: wx,
          y: wy,
          vx: Math.cos(a) * sp,
          vy: Math.sin(a) * sp,
          age: 0,
          maxAge: 0.25 + Math.random() * 0.25,
          color: i % 2 === 0 ? '#fcf048' : '#f85818',
          size: 3,
        });
      }
    }

    _spawnPopup(wx, wy, text, color = '#fcf048') {
      this.popups.push({
        x: wx,
        y: wy,
        text,
        color,
        age: 0,
        maxAge: 1.15,
      });
    }

    _spawnDust(wx, wy, color = '#dcdce4', count = 1) {
      for (let i = 0; i < count; i++) {
        this.particles.push({
          kind: 'dust',
          x: wx + (Math.random() - 0.5) * 10,
          y: wy + (Math.random() - 0.5) * 10,
          vx: (Math.random() - 0.5) * 24,
          vy: (Math.random() - 0.5) * 24,
          age: 0,
          maxAge: 0.28 + Math.random() * 0.16,
          color,
          size: 3 + Math.floor(Math.random() * 2),
        });
      }
    }

    _loop(now) {
      const rawDt = (now - this.lastFrame) / 1000;
      this.lastFrame = now;
      const dt = Math.min(0.05, Math.max(0.001, rawDt));
      this.fps = this.fps * 0.9 + (1 / Math.max(0.001, rawDt)) * 0.1;
      this.animTime += dt;

      if (!this.paused) {
        this._update(dt);
      }
      this._render();
      requestAnimationFrame((t) => this._loop(t));
    }

    _update(dt) {
      if (this.state === 'COUNTDOWN') {
        this.countdownTimer -= dt;
        const step = Math.ceil(this.countdownTimer / 0.72);
        if (step < this.countdownStep && step >= 1 && step <= 3) {
          this.countdownStep = step;
          this.audio.playCountdown(false);
        }
        if (this.countdownTimer <= 0) {
          this.state = 'RACING';
          this.audio.playCountdown(true);
        }
        return;
      }

      if (this.state === 'RACING') {
        this.raceTime += dt;
        this._updateCars(dt);
        this._updateCarCollisions();
        this._updateHazardsAndPickups(dt);
        this._updateProjectiles(dt);
        this._updateParticles(dt);
        this._updateRankings();
        this._updateCamera(dt);

        if (this.shakeTimer > 0) this.shakeTimer = Math.max(0, this.shakeTimer - dt);

        // Update player engine SFX
        const p = this.cars[0];
        const maxSpd = this._getCarParams(p).maxSpeed;
        const lateral = Math.abs(-Math.sin(p.angle) * p.vx + Math.cos(p.angle) * p.vy);
        this.audio.updateEngine(
          p.speed / maxSpd,
          p.boostTimer > 0,
          lateral > 58 && p.speed > 130 && p.spinTimer <= 0,
          !p.finished
        );

        if (p.finished) {
          this._finishRace();
        }
        return;
      }

      if (this.state === 'RACE_RESULT') {
        this.resultTimer += dt;
        this.audio.updateEngine(0, false, false, false);
        return;
      }

      this.audio.updateEngine(0, false, false, false);
    }

    _getCarParams(car) {
      if (car.isPlayer) {
        const st = this.playerStats;
        const tierSpd = st.tier * 28;
        const tierAcc = st.tier * 36;
        const tierGrip = st.tier * 0.55;
        return {
          maxSpeed: 315 + st.speed * 22 + tierSpd,
          accel: 330 + st.turbo * 38 + tierAcc,
          turnRate: 3.05 + st.tires * 0.20 + tierGrip * 0.22,
          grip: 4.8 + st.tires * 0.85 + tierGrip,
          waterFactor: 0.58 + st.tires * 0.055,
        };
      } else {
        // AI scales cleanly with track difficulty + mild rubber-banding to keep races exciting
        const player = this.cars[0];
        const diff = player.progress - car.progress; // positive if player ahead
        // Classic NES R.C. Pro-Am yellow rival pushes harder when behind, slows gently if way ahead
        let rubber = 1.0;
        if (diff > 0.12) {
          rubber = 1.0 + Math.min(0.16, diff * (car.palette === 2 ? 0.24 : 0.16));
        } else if (diff < -0.18) {
          rubber = Math.max(0.84, 1.0 + diff * 0.16);
        }
        const playerTierBoost = this.playerStats.tier * 18 + this.playerStats.speed * 10;
        const base = (305 + playerTierBoost) * this.track.aiBaseSpeed * car.aiSkill * rubber;
        return {
          maxSpeed: base,
          accel: 360 + this.trackIdx * 18,
          turnRate: 4.1,
          grip: 6.4,
          waterFactor: 0.72,
        };
      }
    }

    _updateCars(dt) {
      for (const car of this.cars) {
        // Decrement status timers
        if (car.boostTimer > 0) car.boostTimer = Math.max(0, car.boostTimer - dt);
        if (car.spinTimer > 0) car.spinTimer = Math.max(0, car.spinTimer - dt);
        if (car.spinImmune > 0) car.spinImmune = Math.max(0, car.spinImmune - dt);
        if (car.rollCageTimer > 0) car.rollCageTimer = Math.max(0, car.rollCageTimer - dt);
        if (car.stunTimer > 0) car.stunTimer = Math.max(0, car.stunTimer - dt);
        if (car.waterSlow > 0) car.waterSlow = Math.max(0, car.waterSlow - dt);
        if (car.flashTimer > 0) car.flashTimer = Math.max(0, car.flashTimer - dt);

        const params = this._getCarParams(car);

        // Determine throttle, brake, steering
        let throttle = 0;
        let brake = 0;
        let steer = 0;

        if (car.finished) {
          // Autopilot coast after finish
          throttle = 0.45;
          steer = this._computeAISteer(car, dt, true);
        } else if (car.spinTimer > 0) {
          car.visualSpin += dt * 15.5;
          car.vx *= Math.pow(0.28, dt);
          car.vy *= Math.pow(0.28, dt);
        } else if (car.stunTimer > 0) {
          car.visualSpin += dt * 11;
          car.vx *= Math.pow(0.08, dt);
          car.vy *= Math.pow(0.08, dt);
        } else if (car.isPlayer) {
          car.visualSpin = 0;
          if (this.steerMode === 'rc') {
            if (this.keys['ArrowLeft'] || this.keys['KeyA']) steer -= 1;
            if (this.keys['ArrowRight'] || this.keys['KeyD']) steer += 1;
            if (this.keys['ArrowUp'] || this.keys['KeyW'] || this.keys['KeyZ']) throttle = 1;
            if (this.keys['ArrowDown'] || this.keys['KeyS']) brake = 1;
          } else {
            // Directional screen-space steering mode
            let sx = 0, sy = 0;
            if (this.keys['ArrowLeft'] || this.keys['KeyA']) sx -= 1;
            if (this.keys['ArrowRight'] || this.keys['KeyD']) sx += 1;
            if (this.keys['ArrowUp'] || this.keys['KeyW']) sy -= 1;
            if (this.keys['ArrowDown'] || this.keys['KeyS']) sy += 1;
            if (sx !== 0 || sy !== 0) {
              // Convert desired screen vector to world vector
              const wdx = 0.5 * (sx / ISO_X + sy / ISO_Y);
              const wdy = 0.5 * (sy / ISO_Y - sx / ISO_X);
              const targetAngle = Math.atan2(wdy, wdx);
              const delta = normAngle(targetAngle - car.angle);
              steer = clamp(delta * 3.0, -1, 1);
              throttle = 1;
            } else if (this.keys['KeyZ']) {
              throttle = 1;
            }
          }
        } else {
          car.visualSpin = 0;
          const ai = this._computeAIControl(car, dt);
          steer = ai.steer;
          throttle = ai.throttle;
        }

        // Apply car physics if not spinning/stunned
        if (car.spinTimer <= 0 && car.stunTimer <= 0) {
          const speed = Math.hypot(car.vx, car.vy);
          const turnScale = speed > 22 ? Math.min(1, 0.45 + speed / 140) : 0.65;
          car.angle = normAngle(car.angle + steer * params.turnRate * turnScale * dt);

          const fx = Math.cos(car.angle);
          const fy = Math.sin(car.angle);
          const rx = -fy;
          const ry = fx;

          let vFwd = car.vx * fx + car.vy * fy;
          let vLat = car.vx * rx + car.vy * ry;

          let effMax = params.maxSpeed;
          if (car.boostTimer > 0) effMax *= 1.44;
          if (car.rollCageTimer > 0) effMax *= 1.10;
          if (car.waterSlow > 0) effMax *= params.waterFactor;

          if (throttle > 0) {
            const accelBoost = car.boostTimer > 0 ? 2.1 : 1.0;
            vFwd += throttle * params.accel * accelBoost * dt;
          } else if (brake > 0) {
            if (vFwd > 25) {
              vFwd -= 460 * dt;
            } else {
              vFwd = Math.max(-110, vFwd - 220 * dt);
            }
          } else {
            // Natural rolling drag
            vFwd *= Math.pow(0.24, dt);
          }

          // Clamp speed smoothly
          if (vFwd > effMax) {
            vFwd = vFwd + (effMax - vFwd) * Math.min(1, dt * 6);
          }

          // Lateral tire grip (drifting when turning fast)
          const gripRate = car.waterSlow > 0 ? params.grip * 0.6 : params.grip;
          vLat *= Math.exp(-gripRate * dt);

          car.vx = fx * vFwd + rx * vLat;
          car.vy = fy * vFwd + ry * vLat;

          // Emit skid marks & drift smoke on hard cornering
          if (Math.abs(vLat) > 54 && Math.abs(vFwd) > 125) {
            const rearX = car.x - fx * 12;
            const rearY = car.y - fy * 12;
            if (Math.random() < 0.65) {
              this.skids.push({
                x1: rearX + rx * 7, y1: rearY + ry * 7,
                x2: rearX + rx * 7 - car.vx * dt * 1.4, y2: rearY + ry * 7 - car.vy * dt * 1.4,
                alpha: 0.45,
              });
              this.skids.push({
                x1: rearX - rx * 7, y1: rearY - ry * 7,
                x2: rearX - rx * 7 - car.vx * dt * 1.4, y2: rearY - ry * 7 - car.vy * dt * 1.4,
                alpha: 0.45,
              });
              if (this.skids.length > 260) this.skids.splice(0, 2);
            }
            if (Math.random() < 0.35) {
              this._spawnDust(rearX, rearY, '#e0e0e8', 1);
            }
          }

          // Boost exhaust flame particles
          if (car.boostTimer > 0 && Math.random() < 0.75) {
            this.particles.push({
              kind: 'spark',
              x: car.x - fx * 18 + (Math.random() - 0.5) * 6,
              y: car.y - fy * 18 + (Math.random() - 0.5) * 6,
              vx: -fx * 90 + (Math.random() - 0.5) * 35,
              vy: -fy * 90 + (Math.random() - 0.5) * 35,
              age: 0,
              maxAge: 0.18,
              color: Math.random() < 0.5 ? '#fcf048' : '#f84818',
              size: 4,
            });
          }
        }

        // Integrate position
        car.x += car.vx * dt;
        car.y += car.vy * dt;
        car.speed = Math.hypot(car.vx, car.vy);

        // Track boundary collision & lap progress
        const near = this.track.nearestPoint(car.x, car.y);
        const maxLat = this.track.halfWidth - 15;
        if (Math.abs(near.lateral) > maxLat) {
          const sign = Math.sign(near.lateral) || 1;
          const outX = near.nx * sign;
          const outY = near.ny * sign;
          car.x = near.x + outX * maxLat;
          car.y = near.y + outY * maxLat;

          // Decompose velocity into tangential slide (vt) and outward impact (vn)
          const vn = car.vx * outX + car.vy * outY;
          let vt = car.vx * near.tx + car.vy * near.ty;
          if (vn > 0) {
            // Frame-rate-independent gentle wall-slide drag (preserve momentum on shallow scrapes!)
            const impactRatio = clamp(vn / Math.max(120, car.speed), 0, 1);
            const dragRate = 0.58 - impactRatio * 0.25;
            vt *= Math.pow(dragRate, dt * 3.0);
            const bounce = -Math.min(vn * 0.38, 70);
            car.vx = near.tx * vt + outX * bounce;
            car.vy = near.ty * vt + outY * bounce;

            // Gently nudge heading along the curb on shallow scrapes so car glides smoothly
            const tangentAngle = Math.atan2(near.ty, near.tx);
            const angleDiff = normAngle(tangentAngle - car.angle);
            if (Math.abs(angleDiff) < 1.1) {
              car.angle = normAngle(car.angle + angleDiff * Math.min(1, dt * 5.0));
            }

            if (car.isPlayer && vn > 90) {
              this.audio.playBump();
              this.shakeTimer = 0.09;
              this.shakeMag = 2;
              this._spawnDust(car.x, car.y, '#fcf048', 3);
            }
          }
        }

        // Anti-cheat 4-quadrant lap tracking
        const q = Math.floor(near.t * 4) % 4;
        if (q === car.nextQuad) {
          if (q === 0) {
            car.lap++;
            if (car.isPlayer && car.lap > 1 && car.lap <= this.track.laps) {
              const isFinal = car.lap === this.track.laps;
              this.audio.playLap(isFinal);
              this._spawnPopup(
                car.x,
                car.y,
                isFinal ? 'FINAL LAP!' : `LAP ${car.lap}/${this.track.laps}`,
                isFinal ? '#f84828' : '#fcf048'
              );
              // Respawn letter pickup on new lap if player missed it or needs next letter
              this._refreshLapPickups();
            }
            if (car.lap > this.track.laps && !car.finished) {
              car.finished = true;
              car.finishTime = this.raceTime;
              this.finishOrder.push(car.id);
            }
          }
          car.nextQuad = (car.nextQuad + 1) % 4;
        }

        car.trackT = near.t;
        // Continuous monotonic progress for accurate 1st–4th position sorting
        if (car.lap === 0) {
          car.progress = near.t > 0.5 ? near.t - 1.0 : near.t;
        } else {
          // Handle slight oscillation across the start line
          let adjT = near.t;
          if (car.nextQuad === 1 && near.t > 0.75) adjT = near.t - 1.0;
          if (car.nextQuad === 0 && near.t < 0.25) adjT = near.t + 1.0;
          car.progress = (car.lap - 1) + adjT;
        }
      }
    }

    _computeAISteer(car, dt, coast = false) {
      const lookDist = coast ? 140 : 125 + car.speed * 0.22;
      const targetT = (car.trackT + lookDist / this.track.totalLength) % 1;
      const target = this.track.sampleAtT(targetT, car.aiLane);
      const desired = Math.atan2(target.y - car.y, target.x - car.x);
      const diff = normAngle(desired - car.angle);
      return clamp(diff * 2.8, -1, 1);
    }

    _computeAIControl(car, dt) {
      car.aiLaneTimer -= dt;
      if (car.aiLaneTimer <= 0) {
        car.aiLaneTimer = 1.4 + Math.random() * 2.0;
        car.aiLane = (Math.random() - 0.5) * 0.95;
      }

      // Actively dodge nearby oil/barrier hazards ahead, seek zipper pads
      for (const h of this.hazards) {
        if (!h.alive) continue;
        const ahead = ((h.t - car.trackT) + 1) % 1;
        if (ahead > 0.01 && ahead < 0.08) {
          if (h.type === 'zipper') {
            car.aiLane += (h.u - car.aiLane) * Math.min(1, dt * 6);
          } else if (h.type === 'oil' || h.type === 'barrier') {
            if (Math.abs(car.aiLane - h.u) < 0.35) {
              car.aiLane = h.u > 0 ? -0.48 : 0.48;
            }
          }
        }
      }

      const lookDist = 115 + car.speed * 0.24;
      const targetT = (car.trackT + lookDist / this.track.totalLength) % 1;
      const target = this.track.sampleAtT(targetT, car.aiLane);
      const desired = Math.atan2(target.y - car.y, target.x - car.x);
      const diff = normAngle(desired - car.angle);
      const steer = clamp(diff * 3.1, -1, 1);

      // Slow slightly for sharp upcoming curves
      const curveSample = this.track.sampleAtT((car.trackT + 0.035) % 1, 0);
      const nearAhead = this.track.nearestPoint(curveSample.x, curveSample.y);
      let throttle = 1.0;
      if (Math.abs(diff) > 0.65 || nearAhead.curvature > 0.38) {
        throttle = 0.72;
      }

      // On Track 3+, rivals occasionally fire a missile if aimed straight at another car
      if (this.trackIdx >= 2 && this.raceTime > 4) {
        car.aiFireCooldown -= dt;
        if (car.aiFireCooldown <= 0) {
          for (const other of this.cars) {
            if (other.id === car.id || other.finished || other.stunTimer > 0) continue;
            const dx = other.x - car.x;
            const dy = other.y - car.y;
            const d = Math.hypot(dx, dy);
            if (d > 85 && d < 260) {
              const a = Math.abs(normAngle(Math.atan2(dy, dx) - car.angle));
              if (a < 0.16) {
                this._fireAIMissile(car);
                car.aiFireCooldown = 8.5 + Math.random() * 5.0;
                break;
              }
            }
          }
        }
      }

      return { steer, throttle };
    }

    _updateCarCollisions() {
      const minDist = 30;
      for (let i = 0; i < this.cars.length; i++) {
        for (let j = i + 1; j < this.cars.length; j++) {
          const a = this.cars[i];
          const b = this.cars[j];
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const d = Math.hypot(dx, dy);
          if (d > 0.01 && d < minDist) {
            const nx = dx / d;
            const ny = dy / d;
            const overlap = (minDist - d) * 0.52;
            a.x -= nx * overlap;
            a.y -= ny * overlap;
            b.x += nx * overlap;
            b.y += ny * overlap;

            // Roll Cage ramming check!
            if (a.rollCageTimer > 0 && b.rollCageTimer <= 0 && b.stunTimer <= 0) {
              this._crashCar(b, a.isPlayer);
              continue;
            }
            if (b.rollCageTimer > 0 && a.rollCageTimer <= 0 && a.stunTimer <= 0) {
              this._crashCar(a, b.isPlayer);
              continue;
            }

            // Elastic bump impulse
            const rvx = b.vx - a.vx;
            const rvy = b.vy - a.vy;
            const vn = rvx * nx + rvy * ny;
            if (vn < 0) {
              const imp = -vn * 0.85;
              a.vx -= nx * imp;
              a.vy -= ny * imp;
              b.vx += nx * imp;
              b.vy += ny * imp;
              if (a.isPlayer || b.isPlayer) {
                this.audio.playBump();
                this._spawnDust((a.x + b.x) * 0.5, (a.y + b.y) * 0.5, '#fcf048', 3);
              }
            }
          }
        }
      }
    }

    _crashCar(victim, byPlayer) {
      victim.stunTimer = 1.45;
      victim.vx *= 0.2;
      victim.vy *= 0.2;
      this._spawnExplosion(victim.x, victim.y, true);
      if (byPlayer) {
        this.score += 300;
        this._spawnPopup(victim.x, victim.y, '+300 KO!', '#fcf048');
      }
    }

    _updateHazardsAndPickups(dt) {
      // Respawn non-letter pickups slowly
      for (const p of this.pickups) {
        if (!p.active && p.respawnTimer > 0) {
          p.respawnTimer -= dt;
          if (p.respawnTimer <= 0) p.active = true;
        }
      }

      for (const car of this.cars) {
        // Hazards
        for (const h of this.hazards) {
          if (!h.alive) continue;
          const d = Math.hypot(car.x - h.x, car.y - h.y);
          if (d < h.radius + 12) {
            if (h.type === 'zipper') {
              if (car.boostTimer < 0.5) {
                car.boostTimer = 0.85;
                car.vx += Math.cos(car.angle) * 140;
                car.vy += Math.sin(car.angle) * 140;
                if (car.isPlayer) {
                  this.audio.playZipper();
                  this._spawnPopup(car.x, car.y, 'TURBO!', '#fcf048');
                }
              }
            } else if (h.type === 'oil') {
              if (car.rollCageTimer <= 0 && car.spinTimer <= 0 && car.spinImmune <= 0) {
                car.spinTimer = 0.82;
                car.spinImmune = 1.8;
                if (car.isPlayer) {
                  this.audio.playSpinout();
                  this._spawnPopup(car.x, car.y, 'OIL SPIN!', '#c868ff');
                }
              }
            } else if (h.type === 'water') {
              if (car.rollCageTimer <= 0) {
                if (car.waterSlow <= 0 && car.isPlayer) this.audio.playWater();
                car.waterSlow = 0.25;
                if (Math.random() < 0.45) this._spawnDust(car.x, car.y, '#60d0ff', 1);
              }
            } else if (h.type === 'barrier') {
              if (car.rollCageTimer > 0) {
                h.alive = false;
                this._spawnExplosion(h.x, h.y, false);
                if (car.isPlayer) {
                  this.score += 150;
                  this._spawnPopup(h.x, h.y, 'SMASH +150', '#60f8ff');
                }
              } else {
                const dx = car.x - h.x;
                const dy = car.y - h.y;
                const dl = Math.hypot(dx, dy) || 1;
                car.x = h.x + (dx / dl) * (h.radius + 14);
                car.y = h.y + (dy / dl) * (h.radius + 14);
                car.vx = (dx / dl) * 120;
                car.vy = (dy / dl) * 120;
                if (car.isPlayer) {
                  this.audio.playBump();
                  this.shakeTimer = 0.16;
                  this.shakeMag = 3;
                }
              }
            }
          }
        }

        // Pickups (player only — authentic NES R.C. Pro-Am rule!)
        if (!car.isPlayer) continue;
        for (const p of this.pickups) {
          if (!p.active) continue;
          const d = Math.hypot(car.x - p.x, car.y - p.y);
          if (d < 28) {
            this._collectPickup(car, p);
          }
        }
      }
    }

    _refreshLapPickups() {
      for (const p of this.pickups) {
        if (!p.active && p.type === 'letter') {
          p.active = true;
          p.respawnTimer = 0;
        }
      }
    }

    _collectPickup(car, p) {
      p.active = false;
      p.respawnTimer = p.type === 'letter' ? 0 : 18.0;
      const st = this.playerStats;

      switch (p.type) {
        case 'turbo':
          if (st.turbo < 5) {
            st.turbo++;
            this._spawnPopup(p.x, p.y, 'TURBO UP!', '#f85838');
          } else {
            this.score += 500;
            this._spawnPopup(p.x, p.y, '+500', '#fcf048');
          }
          this.score += 200;
          this.audio.playPickup();
          break;
        case 'tires':
          if (st.tires < 5) {
            st.tires++;
            this._spawnPopup(p.x, p.y, 'TIRES UP!', '#58f088');
          } else {
            this.score += 500;
            this._spawnPopup(p.x, p.y, '+500', '#fcf048');
          }
          this.score += 200;
          this.audio.playPickup();
          break;
        case 'speed':
          if (st.speed < 5) {
            st.speed++;
            this._spawnPopup(p.x, p.y, 'SPEED UP!', '#fcf048');
          } else {
            this.score += 500;
            this._spawnPopup(p.x, p.y, '+500', '#fcf048');
          }
          this.score += 200;
          this.audio.playPickup();
          break;
        case 'rollcage':
          car.rollCageTimer = 6.5;
          this.score += 300;
          this.audio.playRollCage();
          this._spawnPopup(p.x, p.y, 'ROLL CAGE!', '#68f8ff');
          break;
        case 'missile':
          st.weapon = 'missile';
          st.ammo = Math.min(20, st.ammo + 3);
          this.score += 150;
          this.audio.playPickup();
          this._spawnPopup(p.x, p.y, 'MISSILES +3', '#f86848');
          break;
        case 'bomb':
          st.weapon = 'bomb';
          st.ammo = Math.min(20, st.ammo + 3);
          this.score += 150;
          this.audio.playPickup();
          this._spawnPopup(p.x, p.y, 'BOMBS +3', '#fca838');
          break;
        case 'ammo':
          st.ammo = Math.min(20, st.ammo + 4);
          this.score += 150;
          this.audio.playPickup();
          this._spawnPopup(p.x, p.y, 'AMMO +4', '#98f868');
          break;
        case 'star':
          this.score += 1000;
          this.audio.playLetter();
          this._spawnPopup(p.x, p.y, '+1000!', '#fcf048');
          break;
        case 'letter': {
          const idx = this._nextNeededLetterIdx();
          if (idx >= 0) {
            st.letters[idx] = true;
            this.score += 500;
            const letter = BONUS_WORD[idx];
            if (st.letters.every(Boolean)) {
              // Completed P-R-O-A-M! Upgrade vehicle tier!
              st.letters = [false, false, false, false, false];
              this.score += 2500;
              if (st.tier < 2) {
                st.tier++;
                car.tier = st.tier;
                this.upgradedThisRace = true;
                this.audio.playVehicleUpgrade();
                this._spawnPopup(p.x, p.y, `${VEHICLE_NAMES[st.tier]}!`, '#68f8ff');
              } else {
                this.score += 2500;
                this.audio.playVehicleUpgrade();
                this._spawnPopup(p.x, p.y, 'PRO-AM +5000!', '#fcf048');
              }
            } else {
              this.audio.playLetter();
              this._spawnPopup(p.x, p.y, `LETTER "${letter}"!`, '#fcf048');
            }
          } else {
            this.score += 500;
            this.audio.playPickup();
            this._spawnPopup(p.x, p.y, '+500', '#fcf048');
          }
          break;
        }
      }
    }

    _updateProjectiles(dt) {
      for (let i = this.projectiles.length - 1; i >= 0; i--) {
        const pr = this.projectiles[i];
        pr.life -= dt;
        if (pr.life <= 0) {
          this.projectiles.splice(i, 1);
          continue;
        }

        if (pr.type === 'missile') {
          // Mild homing toward nearest car in front cone
          let target = null;
          let bestD = 260;
          for (const c of this.cars) {
            if (c.id === pr.ownerId || c.stunTimer > 0) continue;
            const dx = c.x - pr.x;
            const dy = c.y - pr.y;
            const d = Math.hypot(dx, dy);
            if (d < bestD) {
              const a = Math.abs(normAngle(Math.atan2(dy, dx) - pr.angle));
              if (a < 0.72) {
                bestD = d;
                target = c;
              }
            }
          }
          if (target) {
            const desired = Math.atan2(target.y - pr.y, target.x - pr.x);
            const diff = normAngle(desired - pr.angle);
            pr.angle = normAngle(pr.angle + clamp(diff, -3.5 * dt, 3.5 * dt));
          }
          pr.x += Math.cos(pr.angle) * pr.speed * dt;
          pr.y += Math.sin(pr.angle) * pr.speed * dt;

          // Smoke trail
          if (Math.random() < 0.7) {
            this._spawnDust(pr.x, pr.y, '#fcf090', 1);
          }

          // Wall hit
          const near = this.track.nearestPoint(pr.x, pr.y);
          if (Math.abs(near.lateral) > this.track.halfWidth + 6) {
            this._spawnExplosion(pr.x, pr.y, false);
            this.projectiles.splice(i, 1);
            continue;
          }

          // Barrier hit
          let hit = false;
          for (const h of this.hazards) {
            if (!h.alive || h.type !== 'barrier') continue;
            if (Math.hypot(pr.x - h.x, pr.y - h.y) < 24) {
              h.alive = false;
              this._spawnExplosion(h.x, h.y, false);
              if (pr.ownerId === 0) this.score += 100;
              hit = true;
              break;
            }
          }
          if (hit) {
            this.projectiles.splice(i, 1);
            continue;
          }

          // Car hit
          for (const c of this.cars) {
            if (c.id === pr.ownerId) continue;
            if (Math.hypot(pr.x - c.x, pr.y - c.y) < 25) {
              if (c.rollCageTimer > 0) {
                this._spawnExplosion(pr.x, pr.y, false);
              } else {
                this._crashCar(c, pr.ownerId === 0);
              }
              hit = true;
              break;
            }
          }
          if (hit) this.projectiles.splice(i, 1);
        } else if (pr.type === 'bomb') {
          if (pr.armTimer > 0) {
            pr.armTimer -= dt;
            continue;
          }
          for (const c of this.cars) {
            if (Math.hypot(pr.x - c.x, pr.y - c.y) < 24) {
              if (c.rollCageTimer > 0) {
                this._spawnExplosion(pr.x, pr.y, false);
              } else {
                this._crashCar(c, pr.ownerId === 0 && !c.isPlayer);
              }
              this.projectiles.splice(i, 1);
              break;
            }
          }
        }
      }
    }

    _updateParticles(dt) {
      for (let i = this.particles.length - 1; i >= 0; i--) {
        const pt = this.particles[i];
        pt.age += dt;
        if (pt.age >= pt.maxAge) {
          this.particles.splice(i, 1);
          continue;
        }
        if (pt.vx) pt.x += pt.vx * dt;
        if (pt.vy) pt.y += pt.vy * dt;
      }
      for (let i = this.popups.length - 1; i >= 0; i--) {
        this.popups[i].age += dt;
        if (this.popups[i].age >= this.popups[i].maxAge) {
          this.popups.splice(i, 1);
        }
      }
    }

    _updateRankings() {
      const sorted = [...this.cars].sort((a, b) => {
        if (a.finished && b.finished) return a.finishTime - b.finishTime;
        if (a.finished) return -1;
        if (b.finished) return 1;
        return b.progress - a.progress;
      });
      sorted.forEach((c, idx) => {
        c.place = idx + 1;
      });
    }

    _updateCamera(dt) {
      const p = this.cars[0];
      // Look slightly ahead of player velocity so upcoming isometric corners are super readable
      const leadX = p.x + p.vx * 0.24;
      const leadY = p.y + p.vy * 0.24;
      const iso = worldToIso(leadX, leadY);
      const smooth = 1 - Math.exp(-7.5 * dt);
      this.camera.x += (iso.x - this.camera.x) * smooth;
      this.camera.y += (iso.y - this.camera.y) * smooth;
    }

    _finishRace() {
      const p = this.cars[0];
      this.lastPlace = p.place;
      const placeBonus = [2000, 1200, 700, 0][p.place - 1] || 0;
      const timeBonus = p.place <= 3 ? Math.max(0, Math.round((80 - this.raceTime) * 15)) : 0;
      this.lastScoreGain = placeBonus + timeBonus;
      this.score += this.lastScoreGain;

      if (p.place <= 3) {
        this.trophies.push({ trackId: this.track.id, place: p.place });
        this.audio.playVictory(true);
      } else {
        this.continues--;
        this.audio.playVictory(false);
      }

      this.state = 'RACE_RESULT';
      this.resultTimer = 0;
    }

    _advanceFromResult() {
      this.audio.playMenuSelect();
      if (this.lastPlace <= 3) {
        if (this.trackIdx + 1 >= TRACK_DEFS.length) {
          this.state = 'CHAMPION';
          this.audio.playVictory(true);
        } else {
          this.startRace(this.trackIdx + 1);
        }
      } else {
        if (this.continues <= 0) {
          this.state = 'GAME_OVER';
        } else {
          // Retry same track
          this.startRace(this.trackIdx);
        }
      }
    }

    // ===================== RENDERING =====================
    _render() {
      const ctx = this.ctx;
      ctx.imageSmoothingEnabled = false;
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

      if (this.state === 'LOADING') {
        this._drawText(ctx, this.loadError ? 'ASSET LOAD ERROR' : 'LOADING CARTRIDGE...', CANVAS_W / 2, CANVAS_H / 2, 10, '#fcf048', 'center');
        return;
      }
      if (this.state === 'TITLE') {
        this._renderTitle(ctx);
        return;
      }
      if (this.state === 'TRACK_SELECT') {
        this._renderTrackSelect(ctx);
        return;
      }
      if (this.state === 'RACE_RESULT') {
        this._renderRaceResult(ctx);
        return;
      }
      if (this.state === 'GAME_OVER') {
        this._renderGameOver(ctx);
        return;
      }
      if (this.state === 'CHAMPION') {
        this._renderChampion(ctx);
        return;
      }

      // COUNTDOWN or RACING
      this._renderPlayfield(ctx);
      this._renderTopHUD(ctx);
      this._renderBottomHUD(ctx);

      if (this.state === 'COUNTDOWN') {
        this._renderCountdown(ctx);
      } else if (this.paused) {
        ctx.fillStyle = 'rgba(0,0,0,0.62)';
        ctx.fillRect(0, TOP_HUD_H, CANVAS_W, VIEW_H);
        this._drawText(ctx, 'PAUSED', CANVAS_W / 2, TOP_HUD_H + VIEW_H / 2 - 10, 16, '#fcf048', 'center');
        this._drawText(ctx, 'PRESS P TO RESUME', CANVAS_W / 2, TOP_HUD_H + VIEW_H / 2 + 18, 8, '#f4f4f8', 'center');
      }
    }

    _drawText(ctx, text, x, y, size = 8, color = '#f4f4f8', align = 'left', shadow = true) {
      ctx.font = `${size}px ${FONT_MAIN}`;
      ctx.textAlign = align;
      ctx.textBaseline = 'middle';
      if (shadow) {
        ctx.fillStyle = '#000000';
        ctx.fillText(text, Math.round(x) + 1, Math.round(y) + 1);
      }
      ctx.fillStyle = color;
      ctx.fillText(text, Math.round(x), Math.round(y));
    }

    _drawItemSprite(ctx, key, dx, dy, size) {
      const coords = ITEM_SPRITE[key];
      if (!coords || !this.assets.items) return;
      ctx.drawImage(
        this.assets.items,
        coords[0] * 64,
        coords[1] * 64,
        64,
        64,
        Math.round(dx - size / 2),
        Math.round(dy - size / 2),
        size,
        size
      );
    }

    _renderTitle(ctx) {
      // Draw crisp Nano Banana 3 title art
      if (this.assets.title) {
        ctx.drawImage(this.assets.title, 0, 4, CANVAS_W, 270);
      }

      // Menu options in the pure black bottom area (strict 8px/16px Press Start 2P grid)
      const opts = ['1P CHAMPIONSHIP', 'TRACK SELECT'];
      opts.forEach((label, i) => {
        const y = 278 + i * 22;
        const sel = this.menuIdx === i;
        if (sel) {
          // Animated tiny red RC truck cursor!
          if (this.assets.vehicles) {
            ctx.drawImage(this.assets.vehicles, 4 * 64, 0, 64, 64, 140, y - 14, 24, 24);
          }
        }
        this._drawText(ctx, label, 172, y, 8, sel ? '#fcf048' : '#b4b8cc', 'left');
      });

      if (Math.floor(this.animTime * 2.4) % 2 === 0) {
        this._drawText(ctx, 'PRESS ENTER OR SPACE', CANVAS_W / 2, 330, 8, '#f84828', 'center');
      }
      this._drawText(ctx, '8 TRACKS - 3 VEHICLES - NES EDITION', CANVAS_W / 2, 348, 8, '#8a92b0', 'center', false);
    }

    _renderTrackSelect(ctx) {
      ctx.fillStyle = '#0c1020';
      ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
      this._drawText(ctx, 'SELECT CIRCUIT', CANVAS_W / 2, 26, 16, '#fcf048', 'center');

      // Left list of 8 tracks
      TRACK_DEFS.forEach((t, i) => {
        const y = 66 + i * 30;
        const sel = i === this.selectedTrackIdx;
        if (sel) {
          ctx.fillStyle = '#242a48';
          ctx.fillRect(22, y - 12, 246, 24);
          ctx.strokeStyle = '#fcf048';
          ctx.lineWidth = 2;
          ctx.strokeRect(22, y - 12, 246, 24);
        }
        this._drawText(
          ctx,
          `${t.id}. ${t.name}`,
          32,
          y,
          8,
          sel ? '#fcf048' : '#b8bed4',
          'left'
        );
      });

      // Right side: miniature track preview & info card
      const def = TRACK_DEFS[this.selectedTrackIdx];
      ctx.fillStyle = '#14192e';
      ctx.fillRect(284, 54, 174, 236);
      ctx.strokeStyle = '#444c74';
      ctx.lineWidth = 2;
      ctx.strokeRect(284, 54, 174, 236);

      // Draw track outline preview
      const pts = def.points.map(([x, y]) => worldToIso(x, y));
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const p of pts) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
      }
      const sc = Math.min(130 / (maxX - minX || 1), 100 / (maxY - minY || 1));
      const cx = 371;
      const cy = 128;
      const mx = (minX + maxX) * 0.5;
      const my = (minY + maxY) * 0.5;

      ctx.strokeStyle = '#e83018';
      ctx.lineWidth = 7;
      ctx.beginPath();
      pts.forEach((p, idx) => {
        const px = cx + (p.x - mx) * sc;
        const py = cy + (p.y - my) * sc;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.stroke();

      ctx.strokeStyle = '#808898';
      ctx.lineWidth = 4;
      ctx.stroke();

      // Checkered start/finish marker on preview
      const s0 = {
        x: cx + ((pts[0].x + pts[1].x) * 0.5 - mx) * sc,
        y: cy + ((pts[0].y + pts[1].y) * 0.5 - my) * sc,
      };
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(Math.round(s0.x - 3), Math.round(s0.y - 3), 6, 6);
      ctx.fillStyle = '#101218';
      ctx.fillRect(Math.round(s0.x - 1), Math.round(s0.y - 1), 2, 2);

      this._drawText(ctx, `TRACK ${def.id}/8`, 371, 206, 8, '#fcf048', 'center');
      this._drawText(ctx, `${def.laps} LAPS`, 371, 226, 8, '#f4f4f8', 'center');
      this._drawText(ctx, def.theme.toUpperCase(), 371, 248, 8, '#88d8f8', 'center');

      // Show vehicle tier icon
      const previewTier = this.selectedTrackIdx >= 5 ? 2 : this.selectedTrackIdx >= 2 ? 1 : 0;
      this._drawText(ctx, VEHICLE_NAMES[previewTier], 371, 272, 8, '#88f888', 'center');

      this._drawText(ctx, 'ENTER: RACE   ESC: BACK', CANVAS_W / 2, 332, 8, '#9ca4c0', 'center');
    }

    _renderPlayfield(ctx) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, TOP_HUD_H, CANVAS_W, VIEW_H);
      ctx.clip();

      const sxShake = this.shakeTimer > 0 ? (Math.random() - 0.5) * this.shakeMag * 2 : 0;
      const syShake = this.shakeTimer > 0 ? (Math.random() - 0.5) * this.shakeMag * 2 : 0;

      const viewCx = CANVAS_W / 2 + sxShake;
      const viewCy = TOP_HUD_H + VIEW_H / 2 + syShake;
      const camX = Math.round(this.camera.x);
      const camY = Math.round(this.camera.y);

      const toScreen = (wx, wy) => {
        const iso = worldToIso(wx, wy);
        return {
          x: iso.x - camX + viewCx,
          y: iso.y - camY + viewCy,
        };
      };

      // 1. Pre-rendered isometric track canvas
      ctx.drawImage(
        this.track.canvas,
        Math.round(this.track.isoMinX - camX + viewCx),
        Math.round(this.track.isoMinY - camY + viewCy)
      );

      // 2. Tire skid marks on asphalt
      ctx.strokeStyle = 'rgba(20, 20, 24, 0.45)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (const sk of this.skids) {
        const a = toScreen(sk.x1, sk.y1);
        const b = toScreen(sk.x2, sk.y2);
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
      }
      ctx.stroke();

      // 3. Flat ground hazards (oil slicks, water puddles, zipper boost pads)
      for (const h of this.hazards) {
        if (!h.alive || h.type === 'barrier') continue;
        const sc = toScreen(h.x, h.y);
        if (sc.x < -50 || sc.x > CANVAS_W + 50 || sc.y < TOP_HUD_H - 50 || sc.y > CANVAS_H) continue;

        if (h.type === 'zipper') {
          // Draw crisp glowing animated zipper pad oriented with the track direction
          const cos = Math.cos(h.angle);
          const sin = Math.sin(h.angle);
          const sdx = (cos - sin) * ISO_X;
          const sdy = (cos + sin) * ISO_Y;
          const sa = Math.atan2(sdy, sdx);
          ctx.save();
          ctx.translate(Math.round(sc.x), Math.round(sc.y));
          ctx.rotate(sa);
          ctx.fillStyle = '#181820';
          ctx.fillRect(-18, -11, 36, 22);
          ctx.fillStyle = '#d82018';
          ctx.fillRect(-16, -9, 32, 18);
          const phase = Math.floor(this.animTime * 12) % 3;
          for (let k = 0; k < 3; k++) {
            const cx = -10 + k * 9;
            ctx.fillStyle = k === phase ? '#ffffff' : '#fcf038';
            ctx.beginPath();
            ctx.moveTo(cx - 3, -6);
            ctx.lineTo(cx + 4, 0);
            ctx.lineTo(cx - 3, 6);
            ctx.lineTo(cx, 6);
            ctx.lineTo(cx + 7, 0);
            ctx.lineTo(cx, -6);
            ctx.closePath();
            ctx.fill();
          }
          ctx.restore();
        } else if (h.type === 'oil') {
          this._drawItemSprite(ctx, 'oil', sc.x, sc.y, 40);
        } else if (h.type === 'water') {
          this._drawItemSprite(ctx, 'water', sc.x, sc.y, 44);
        }
      }

      // 4. Depth-sorted upright entities: barriers, pickups, bombs, missiles, cars, explosions
      const drawList = [];

      for (const h of this.hazards) {
        if (!h.alive || h.type !== 'barrier') continue;
        const sc = toScreen(h.x, h.y);
        drawList.push({ sy: sc.y, fn: () => this._drawItemSprite(ctx, 'barrier', sc.x, sc.y - 6, 34) });
      }

      const neededIdx = this._nextNeededLetterIdx();
      for (const p of this.pickups) {
        if (!p.active) continue;
        const sc = toScreen(p.x, p.y);
        if (sc.x < -40 || sc.x > CANVAS_W + 40 || sc.y < TOP_HUD_H - 40 || sc.y > CANVAS_H) continue;
        const bob = Math.sin(this.animTime * 6 + p.bobPhase) * 2.5;
        drawList.push({
          sy: sc.y,
          fn: () => {
            // Ground shadow
            ctx.fillStyle = 'rgba(0,0,0,0.35)';
            ctx.fillRect(Math.round(sc.x - 8), Math.round(sc.y - 2), 16, 5);
            if (p.type === 'letter') {
              const ch = neededIdx >= 0 ? BONUS_WORD[neededIdx] : '★';
              const pulse = Math.floor(this.animTime * 8) % 2 === 0;
              ctx.fillStyle = '#141018';
              ctx.fillRect(Math.round(sc.x - 10), Math.round(sc.y - 18 + bob), 20, 20);
              ctx.fillStyle = pulse ? '#fcf038' : '#f89818';
              ctx.fillRect(Math.round(sc.x - 9), Math.round(sc.y - 17 + bob), 18, 18);
              ctx.fillStyle = '#241838';
              ctx.fillRect(Math.round(sc.x - 7), Math.round(sc.y - 15 + bob), 14, 14);
              this._drawText(ctx, ch, sc.x, sc.y - 8 + bob, 9, pulse ? '#ffffff' : '#fcf038', 'center', false);
            } else {
              this._drawItemSprite(ctx, p.type, sc.x, sc.y - 8 + bob, 26);
            }
          },
        });
      }

      for (const pr of this.projectiles) {
        const sc = toScreen(pr.x, pr.y);
        drawList.push({
          sy: sc.y,
          fn: () => {
            if (pr.type === 'bomb') {
              const blink = pr.armTimer <= 0 && Math.floor(this.animTime * 12) % 2 === 0;
              this._drawItemSprite(ctx, 'bomb', sc.x, sc.y - 5, blink ? 26 : 22);
            } else {
              const cos = Math.cos(pr.angle);
              const sin = Math.sin(pr.angle);
              const sa = Math.atan2((cos + sin) * ISO_Y, (cos - sin) * ISO_X);
              ctx.save();
              ctx.translate(Math.round(sc.x), Math.round(sc.y - 6));
              // Item rocket points up-right (-45 deg), so adjust rotation by +pi/4
              ctx.rotate(sa + Math.PI / 4);
              this._drawItemSprite(ctx, 'missile', 0, 0, 26);
              ctx.restore();
            }
          },
        });
      }

      for (const car of this.cars) {
        const sc = toScreen(car.x, car.y);
        drawList.push({
          sy: sc.y,
          fn: () => this._renderCar(ctx, car, sc.x, sc.y),
        });
      }

      for (const pt of this.particles) {
        const sc = toScreen(pt.x, pt.y);
        drawList.push({
          sy: sc.y + (pt.kind === 'explosion' ? 12 : 0),
          fn: () => {
            if (pt.kind === 'explosion') {
              const frame = pt.age < pt.maxAge * 0.42 ? 'explode1' : 'explode2';
              const sz = Math.round(52 * pt.scale * (0.85 + 0.35 * (pt.age / pt.maxAge)));
              this._drawItemSprite(ctx, frame, sc.x, sc.y - 10, sz);
            } else {
              ctx.fillStyle = pt.color;
              const s = pt.size;
              ctx.fillRect(Math.round(sc.x - s / 2), Math.round(sc.y - s / 2), s, s);
            }
          },
        });
      }

      drawList.sort((a, b) => a.sy - b.sy);
      for (const item of drawList) item.fn();

      // 5. Floating score / upgrade popups
      for (const pop of this.popups) {
        const sc = toScreen(pop.x, pop.y);
        const rise = (pop.age / pop.maxAge) * 26;
        this._drawText(ctx, pop.text, sc.x, sc.y - 26 - rise, 7, pop.color, 'center');
      }

      ctx.restore();
    }

    _renderCar(ctx, car, sx, sy) {
      // Ground drop shadow
      ctx.fillStyle = 'rgba(0,0,0,0.42)';
      ctx.beginPath();
      ctx.ellipse(Math.round(sx), Math.round(sy + 2), 18, 9, 0, 0, Math.PI * 2);
      ctx.fill();

      // Compute exact isometric screen-projected heading angle -> sprite col 0..15
      const drawAngle = car.angle + car.visualSpin;
      const cos = Math.cos(drawAngle);
      const sin = Math.sin(drawAngle);
      const sdx = (cos - sin) * ISO_X;
      const sdy = (cos + sin) * ISO_Y;
      const sa = Math.atan2(sdy, sdx);
      const cw = ((sa + Math.PI / 2) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2);
      const col = Math.round(cw / (Math.PI / 8)) % 16;

      // Flash electric cyan/white palette when Roll Cage is active!
      let pal = car.palette;
      if (car.rollCageTimer > 0 && Math.floor(this.animTime * 16) % 2 === 0) {
        pal = 4;
      }
      const row = car.tier * 5 + pal;

      const size = 50;
      const drawX = Math.round(sx - size * 0.5);
      const drawY = Math.round(sy - size * 0.60);

      if (this.assets.vehicles) {
        ctx.drawImage(
          this.assets.vehicles,
          col * 64,
          row * 64,
          64,
          64,
          drawX,
          drawY,
          size,
          size
        );
      }

      // Subtle roll-cage sparkle ring
      if (car.rollCageTimer > 0) {
        ctx.strokeStyle = Math.floor(this.animTime * 14) % 2 === 0 ? '#68f8ff' : '#fcf048';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.ellipse(Math.round(sx), Math.round(sy - 4), 22, 13, 0, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Tiny "1P" indicator arrow above player car during countdown & first 2.5s
      if (car.isPlayer && (this.state === 'COUNTDOWN' || this.raceTime < 2.5)) {
        const bob = Math.sin(this.animTime * 10) * 2;
        this._drawText(ctx, '1P', sx, sy - 34 + bob, 7, '#fcf048', 'center');
      }
    }

    _renderTopHUD(ctx) {
      ctx.fillStyle = '#080a10';
      ctx.fillRect(0, 0, CANVAS_W, TOP_HUD_H);
      ctx.fillStyle = '#38405c';
      ctx.fillRect(0, TOP_HUD_H - 2, CANVAS_W, 2);

      const p = this.cars[0];
      const dispLap = clamp(p.lap, 1, this.track.laps);

      // Strict 8px native Press Start 2P grid for razor-sharp digits & labels
      this._drawText(ctx, 'SCORE', 8, 9, 8, '#9098b8', 'left', false);
      this._drawText(ctx, String(this.score).padStart(6, '0'), 8, 22, 8, '#f8f8fc', 'left', false);

      this._drawText(ctx, `TRK ${this.track.id}`, 84, 9, 8, '#9098b8', 'left', false);
      this._drawText(ctx, `L ${dispLap}/${this.track.laps}`, 84, 22, 8, '#fcf048', 'left', false);

      const posCol = p.place === 1 ? '#fcf048' : p.place <= 3 ? '#68f088' : '#f84838';
      this._drawText(ctx, 'POS', 154, 9, 8, '#9098b8', 'left', false);
      this._drawText(ctx, PLACE_STR[p.place - 1], 154, 22, 8, posCol, 'left', false);

      this._drawText(ctx, 'TIME', 214, 9, 8, '#9098b8', 'left', false);
      this._drawText(ctx, formatTime(this.raceTime), 214, 22, 8, '#88d8f8', 'left', false);

      // Far Right: Collectible P-R-O-A-M letter slots
      this._drawText(ctx, 'UPGRADE', 348, 8, 8, '#9098b8', 'left', false);
      BONUS_WORD.forEach((ch, idx) => {
        const got = this.playerStats.letters[idx];
        const bx = 348 + idx * 24;
        const by = 14;
        ctx.fillStyle = got ? '#fcf038' : '#1b1f32';
        ctx.fillRect(bx, by, 20, 15);
        ctx.strokeStyle = got ? '#f88818' : '#3a4260';
        ctx.lineWidth = 1;
        ctx.strokeRect(bx + 0.5, by + 0.5, 19, 14);
        this._drawText(ctx, ch, bx + 10, by + 8, 8, got ? '#140c08' : '#4a5272', 'center', false);
      });
    }

    _renderBottomHUD(ctx) {
      const y0 = CANVAS_H - BOT_HUD_H;
      ctx.fillStyle = '#080a10';
      ctx.fillRect(0, y0, CANVAS_W, BOT_HUD_H);
      ctx.fillStyle = '#38405c';
      ctx.fillRect(0, y0, CANVAS_W, 2);

      const st = this.playerStats;
      const p = this.cars[0];

      // 1. Classic R.C. Pro-Am 3 Upgrade Meters (TURBO, TIRES, SPEED)
      const drawBar = (label, val, row, fillCol) => {
        const y = y0 + 10 + row * 13;
        this._drawText(ctx, label, 8, y + 3, 8, '#c4cae0', 'left', false);
        for (let k = 0; k < 5; k++) {
          const bx = 60 + k * 14;
          ctx.fillStyle = k < val ? fillCol : '#1b2034';
          ctx.fillRect(bx, y - 1, 11, 8);
          ctx.strokeStyle = '#38405c';
          ctx.lineWidth = 1;
          ctx.strokeRect(bx + 0.5, y - 0.5, 10, 7);
        }
      };
      drawBar('TURBO', st.turbo, 0, '#f84828');
      drawBar('TIRES', st.tires, 1, '#48e878');
      drawBar('SPEED', st.speed, 2, '#fcf038');

      // 2. Speedometer + Vehicle Tier
      const mph = Math.round(p.speed * 0.28);
      this._drawText(ctx, VEHICLE_NAMES[st.tier], 140, y0 + 11, 8, '#88d8f8', 'left', false);
      this._drawText(ctx, `${String(mph).padStart(3, '0')} MPH`, 140, y0 + 25, 8, p.boostTimer > 0 ? '#fcf048' : '#f8f8fc', 'left', false);
      this._drawText(ctx, `CONT ${this.continues}`, 140, y0 + 39, 8, '#9ca4c0', 'left', false);

      // 3. Weapon & Ammo box
      ctx.fillStyle = '#141828';
      ctx.fillRect(242, y0 + 6, 110, 36);
      ctx.strokeStyle = '#3c4464';
      ctx.lineWidth = 1;
      ctx.strokeRect(242.5, y0 + 6.5, 109, 35);

      this._drawItemSprite(ctx, st.weapon, 260, y0 + 24, 24);
      this._drawText(ctx, st.weapon.toUpperCase(), 278, y0 + 16, 8, '#c4cae0', 'left', false);
      this._drawText(ctx, `x${String(st.ammo).padStart(2, '0')}`, 278, y0 + 31, 8, st.ammo > 0 ? '#fcf048' : '#f84838', 'left', false);

      // 4. Mini-Map Radar (bottom right)
      const mapX = 362;
      const mapY = y0 + 5;
      const mapW = 110;
      const mapH = 38;
      ctx.fillStyle = '#101422';
      ctx.fillRect(mapX, mapY, mapW, mapH);
      ctx.strokeStyle = '#3c4464';
      ctx.strokeRect(mapX + 0.5, mapY + 0.5, mapW - 1, mapH - 1);

      const pad = 6;
      const scX = (mapW - pad * 2) / (this.track.isoWidth - 360 || 1);
      const scY = (mapH - pad * 2) / (this.track.isoHeight - 360 || 1);
      const sc = Math.min(scX, scY);
      const tcx = this.track.isoMinX + this.track.isoWidth * 0.5;
      const tcy = this.track.isoMinY + this.track.isoHeight * 0.5;
      const mcx = mapX + mapW * 0.5;
      const mcy = mapY + mapH * 0.5;

      ctx.strokeStyle = '#5e6682';
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < this.track.samples.length; i += 4) {
        const s = this.track.samples[i];
        const iso = worldToIso(s.x, s.y);
        const px = mcx + (iso.x - tcx) * sc;
        const py = mcy + (iso.y - tcy) * sc;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.stroke();

      // Car blips on minimap
      for (let i = this.cars.length - 1; i >= 0; i--) {
        const c = this.cars[i];
        const iso = worldToIso(c.x, c.y);
        const px = mcx + (iso.x - tcx) * sc;
        const py = mcy + (iso.y - tcy) * sc;
        ctx.fillStyle = c.isPlayer ? '#ffffff' : c.color;
        ctx.fillRect(Math.round(px - 2), Math.round(py - 2), c.isPlayer ? 5 : 4, c.isPlayer ? 5 : 4);
        if (c.isPlayer) {
          ctx.fillStyle = '#f83018';
          ctx.fillRect(Math.round(px - 1), Math.round(py - 1), 3, 3);
        }
      }
    }

    _renderCountdown(ctx) {
      // Classic NES Track Banner + Stoplight (positioned cleanly above the 4-car grid)
      ctx.fillStyle = 'rgba(8, 10, 18, 0.88)';
      ctx.fillRect(88, TOP_HUD_H + 8, 304, 44);
      ctx.strokeStyle = '#fcf048';
      ctx.lineWidth = 2;
      ctx.strokeRect(88, TOP_HUD_H + 8, 304, 44);

      this._drawText(ctx, `TRACK ${this.track.id}: ${this.track.name}`, CANVAS_W / 2, TOP_HUD_H + 22, 8, '#fcf048', 'center');
      this._drawText(ctx, `${this.track.laps} LAPS - FINISH TOP 3`, CANVAS_W / 2, TOP_HUD_H + 39, 8, '#d8dcf0', 'center');

      // 3-light racing gantry
      const lightW = 96;
      const lx = (CANVAS_W - lightW) / 2;
      const ly = TOP_HUD_H + 58;
      ctx.fillStyle = '#181a24';
      ctx.fillRect(lx, ly, lightW, 24);
      ctx.strokeStyle = '#606884';
      ctx.strokeRect(lx, ly, lightW, 24);

      const lit = 4 - this.countdownStep; // 1, 2, 3
      for (let k = 0; k < 3; k++) {
        const cx = lx + 18 + k * 30;
        const cy = ly + 12;
        ctx.fillStyle = k < lit ? '#f83018' : '#301418';
        ctx.beginPath();
        ctx.arc(cx, cy, 7, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    _renderRaceResult(ctx) {
      ctx.fillStyle = '#0c1020';
      ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

      const won = this.lastPlace <= 3;
      this._drawText(
        ctx,
        won ? `FINISHED ${PLACE_STR[this.lastPlace - 1]}!` : 'FINISHED 4TH — DID NOT QUALIFY',
        CANVAS_W / 2,
        36,
        won ? 14 : 10,
        won ? '#fcf048' : '#f84838',
        'center'
      );

      // Trophy display
      if (won) {
        const key = this.lastPlace === 1 ? 'trophyGold' : 'trophySilver';
        this._drawItemSprite(ctx, key, CANVAS_W / 2, 102, 74);
      } else {
        this._drawText(ctx, `CONTINUES LEFT: ${this.continues}`, CANVAS_W / 2, 102, 10, '#f88868', 'center');
      }

      // Stats box
      ctx.fillStyle = '#161b30';
      ctx.fillRect(88, 148, 304, 102);
      ctx.strokeStyle = '#485078';
      ctx.lineWidth = 2;
      ctx.strokeRect(88, 148, 304, 102);

      this._drawText(ctx, `TRACK ${this.track.id}: ${this.track.name}`, 104, 168, 7, '#88d8f8', 'left');
      this._drawText(ctx, `RACE TIME:   ${formatTime(this.raceTime)}`, 104, 188, 8, '#f4f4f8', 'left');
      this._drawText(ctx, `RACE BONUS: +${this.lastScoreGain}`, 104, 208, 8, '#68f888', 'left');
      this._drawText(ctx, `TOTAL SCORE: ${String(this.score).padStart(6, '0')}`, 104, 228, 8, '#fcf048', 'left');

      // Trophy shelf (collected trophies across circuit)
      this._drawText(ctx, `TROPHY SHELF (${this.trophies.length}/${TRACK_DEFS.length})`, CANVAS_W / 2, 268, 7, '#9ca4c0', 'center');
      for (let i = 0; i < TRACK_DEFS.length; i++) {
        const tx = 72 + i * 48;
        const ty = 294;
        ctx.fillStyle = '#181d32';
        ctx.fillRect(tx - 16, ty - 14, 32, 28);
        const tr = this.trophies[i];
        if (tr) {
          this._drawItemSprite(ctx, tr.place === 1 ? 'trophyGold' : 'trophySilver', tx, ty, 24);
        } else {
          this._drawText(ctx, `${i + 1}`, tx, ty, 7, '#3c4462', 'center', false);
        }
      }

      if (Math.floor(this.animTime * 2.6) % 2 === 0) {
        const prompt = won
          ? (this.trackIdx + 1 >= TRACK_DEFS.length ? 'ENTER: CLAIM CHAMPIONSHIP' : 'ENTER: NEXT TRACK')
          : (this.continues > 0 ? 'ENTER: RETRY TRACK' : 'ENTER: CONTINUE');
        this._drawText(ctx, prompt, CANVAS_W / 2, 338, 8, '#fcf048', 'center');
      }
    }

    _renderGameOver(ctx) {
      ctx.fillStyle = '#08060c';
      ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
      this._drawText(ctx, 'GAME OVER', CANVAS_W / 2, 118, 22, '#f83828', 'center');
      this._drawText(ctx, `FINAL SCORE: ${String(this.score).padStart(6, '0')}`, CANVAS_W / 2, 174, 10, '#fcf048', 'center');
      this._drawText(ctx, `TROPHIES WON: ${this.trophies.length}`, CANVAS_W / 2, 206, 9, '#d8dcf0', 'center');
      if (Math.floor(this.animTime * 2.5) % 2 === 0) {
        this._drawText(ctx, 'PRESS ENTER FOR TITLE', CANVAS_W / 2, 280, 9, '#88d8f8', 'center');
      }
    }

    _renderChampion(ctx) {
      ctx.fillStyle = '#0c1024';
      ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
      this._drawText(ctx, 'R.C. PRO-AM CHAMPION!', CANVAS_W / 2, 54, 15, '#fcf048', 'center');
      this._drawItemSprite(ctx, 'trophyGold', CANVAS_W / 2, 134, 92);
      this._drawText(ctx, `FINAL SCORE: ${String(this.score).padStart(6, '0')}`, CANVAS_W / 2, 212, 10, '#68f888', 'center');
      this._drawText(ctx, `VEHICLE: ${VEHICLE_NAMES[this.playerStats.tier]}`, CANVAS_W / 2, 240, 8, '#88d8f8', 'center');
      this._drawText(ctx, `ALL ${TRACK_DEFS.length} CIRCUITS CONQUERED!`, CANVAS_W / 2, 268, 8, '#f4f4f8', 'center');
      if (Math.floor(this.animTime * 2.5) % 2 === 0) {
        this._drawText(ctx, 'PRESS ENTER TO PLAY AGAIN', CANVAS_W / 2, 318, 8, '#fcf048', 'center');
      }
    }

    _exposeDebug() {
      global.__RC_PRO_AM__ = {
        getState: () => ({
          state: this.state,
          paused: this.paused,
          trackId: this.track ? this.track.id : null,
          trackName: this.track ? this.track.name : null,
          score: this.score,
          fps: Math.round(this.fps),
          steerMode: this.steerMode,
          player: this.cars[0]
            ? {
                x: Math.round(this.cars[0].x),
                y: Math.round(this.cars[0].y),
                speed: Math.round(this.cars[0].speed),
                lap: this.cars[0].lap,
                place: this.cars[0].place,
                tier: this.cars[0].tier,
                ammo: this.playerStats.ammo,
                weapon: this.playerStats.weapon,
              }
            : null,
        }),
        startTrack: (idx) => {
          this.resetCampaign();
          this.startRace(idx);
        },
        setTier: (tier) => {
          this.playerStats.tier = clamp(tier, 0, 2);
          if (this.cars[0]) this.cars[0].tier = this.playerStats.tier;
        },
      };
    }
  }

  global.addEventListener('DOMContentLoaded', () => {
    new RCProAmGame();
  });
})(window);

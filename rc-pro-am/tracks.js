// Track definitions, spline geometry, spatial lookup, and pre-rendered NES isometric track canvas
(function (global) {
  'use strict';

  // Exact 2:1 dimetric isometric projection
  const ISO_X = 0.85;
  const ISO_Y = 0.425;

  function worldToIso(wx, wy) {
    return {
      x: (wx - wy) * ISO_X,
      y: (wx + wy) * ISO_Y,
    };
  }

  function isoToWorld(sx, sy) {
    const a = sx / ISO_X;
    const b = sy / ISO_Y;
    return {
      x: 0.5 * (a + b),
      y: 0.5 * (b - a),
    };
  }

  // Authentic NES-inspired track palettes
  const THEMES = {
    meadow: {
      groundA: '#2c8428',
      groundB: '#247020',
      groundSpeck: '#40a438',
      road: '#545864',
      roadEdge: '#383c48',
      roadLine: '#848896',
      curbA: '#e42818',
      curbB: '#f4f4f8',
      wallTop: '#9c9ca8',
      wallSide: '#4a4a58',
      propType: 'pine',
    },
    desert: {
      groundA: '#c88838',
      groundB: '#b47428',
      groundSpeck: '#e0a450',
      road: '#5c5458',
      roadEdge: '#3c3438',
      roadLine: '#988c8c',
      curbA: '#e85818',
      curbB: '#fcf4d4',
      wallTop: '#b89468',
      wallSide: '#6c4c2c',
      propType: 'cactus',
    },
    forest: {
      groundA: '#1c6430',
      groundB: '#165226',
      groundSpeck: '#2e8442',
      road: '#4c5260',
      roadEdge: '#303440',
      roadLine: '#7c8498',
      curbA: '#2068f0',
      curbB: '#f4f4f8',
      wallTop: '#8894a8',
      wallSide: '#3c4658',
      propType: 'pine',
    },
    stadium: {
      groundA: '#389430',
      groundB: '#2e7e28',
      groundSpeck: '#50b044',
      road: '#484c58',
      roadEdge: '#2c303a',
      roadLine: '#b8b840',
      curbA: '#f4c018',
      curbB: '#e42818',
      wallTop: '#b0b4c0',
      wallSide: '#545868',
      propType: 'tires',
    },
    refinery: {
      groundA: '#6c5444',
      groundB: '#5c4436',
      groundSpeck: '#846a58',
      road: '#464850',
      roadEdge: '#2a2c32',
      roadLine: '#b07838',
      curbA: '#f49018',
      curbB: '#24242c',
      wallTop: '#8c8078',
      wallSide: '#443c38',
      propType: 'tires',
    },
    harbor: {
      groundA: '#1c6ca8',
      groundB: '#165c94',
      groundSpeck: '#4098d8',
      road: '#585c66',
      roadEdge: '#383c44',
      roadLine: '#9aa0b0',
      curbA: '#e83020',
      curbB: '#f4f4f8',
      wallTop: '#c4b89c',
      wallSide: '#786c58',
      propType: 'lamp',
    },
    alpine: {
      groundA: '#b8cce0',
      groundB: '#a4b8d0',
      groundSpeck: '#e8f4fc',
      road: '#4c5262',
      roadEdge: '#2e3444',
      roadLine: '#8898b0',
      curbA: '#1878f0',
      curbB: '#f8f8fc',
      wallTop: '#7888a0',
      wallSide: '#3c4860',
      propType: 'snowpine',
    },
    finals: {
      groundA: '#202438',
      groundB: '#181c2e',
      groundSpeck: '#343c5c',
      road: '#4a4e5e',
      roadEdge: '#282c3a',
      roadLine: '#f8c828',
      curbA: '#f42838',
      curbB: '#fcf048',
      wallTop: '#a4a8c0',
      wallSide: '#464a64',
      propType: 'lamp',
    },
  };

  // 8 handcrafted closed-loop circuits (control points in world coordinates, CCW or CW loop)
  // Carefully checked so minimum clearance between non-adjacent segments >> 2 * roadHalfWidth.
  const TRACK_DEFS = [
    {
      id: 1,
      name: 'MEADOW OVAL',
      laps: 3,
      roadHalfWidth: 84,
      theme: 'meadow',
      aiBaseSpeed: 0.90,
      points: [
        [-420, -280], [0, -300], [420, -280],
        [620, -140], [620, 140], [420, 290],
        [120, 270], [-120, 320], [-440, 280],
        [-620, 130], [-620, -140],
      ],
      hazards: [
        { type: 'zipper', t: 0.14, u: 0.0 },
        { type: 'oil', t: 0.34, u: -0.25 },
        { type: 'water', t: 0.56, u: 0.2 },
        { type: 'zipper', t: 0.72, u: 0.0 },
        { type: 'oil', t: 0.86, u: 0.25 },
      ],
      pickups: [
        { type: 'turbo', t: 0.10, u: -0.42 },
        { type: 'letter', t: 0.26, u: 0.45 },
        { type: 'missile', t: 0.46, u: -0.35 },
        { type: 'tires', t: 0.64, u: -0.40 },
        { type: 'speed', t: 0.80, u: 0.40 },
        { type: 'ammo', t: 0.92, u: -0.30 },
      ],
    },
    {
      id: 2,
      name: 'SUNSET CANYON',
      laps: 3,
      roadHalfWidth: 82,
      theme: 'desert',
      aiBaseSpeed: 0.94,
      points: [
        [-480, -340], [80, -360], [560, -320],
        [720, -100], [560, 140], [220, 120],
        [140, 340], [-180, 440], [-560, 360],
        [-700, 120], [-660, -160],
      ],
      hazards: [
        { type: 'zipper', t: 0.11, u: 0.0 },
        { type: 'oil', t: 0.27, u: 0.25 },
        { type: 'barrier', t: 0.42, u: -0.42 },
        { type: 'water', t: 0.54, u: 0.15 },
        { type: 'zipper', t: 0.68, u: -0.1 },
        { type: 'oil', t: 0.82, u: -0.22 },
      ],
      pickups: [
        { type: 'speed', t: 0.18, u: -0.45 },
        { type: 'bomb', t: 0.35, u: 0.38 },
        { type: 'letter', t: 0.50, u: -0.45 },
        { type: 'tires', t: 0.62, u: 0.42 },
        { type: 'rollcage', t: 0.76, u: 0.35 },
        { type: 'missile', t: 0.89, u: -0.35 },
      ],
    },
    {
      id: 3,
      name: 'TWIN HAIRPINS',
      laps: 3,
      roadHalfWidth: 80,
      theme: 'forest',
      aiBaseSpeed: 0.97,
      points: [
        [-540, -400], [160, -420], [660, -340],
        [760, -80], [520, 80], [260, -40],
        [140, 180], [480, 320], [440, 520],
        [-80, 540], [-560, 420], [-720, 140],
        [-700, -180],
      ],
      hazards: [
        { type: 'zipper', t: 0.10, u: 0.0 },
        { type: 'oil', t: 0.24, u: -0.25 },
        { type: 'water', t: 0.37, u: 0.25 },
        { type: 'barrier', t: 0.49, u: 0.40 },
        { type: 'oil', t: 0.62, u: -0.20 },
        { type: 'zipper', t: 0.74, u: 0.0 },
        { type: 'water', t: 0.86, u: 0.22 },
      ],
      pickups: [
        { type: 'turbo', t: 0.15, u: 0.42 },
        { type: 'missile', t: 0.30, u: -0.42 },
        { type: 'letter', t: 0.45, u: -0.40 },
        { type: 'tires', t: 0.58, u: 0.44 },
        { type: 'ammo', t: 0.70, u: -0.38 },
        { type: 'speed', t: 0.82, u: -0.42 },
        { type: 'star', t: 0.92, u: 0.36 },
      ],
    },
    {
      id: 4,
      name: 'ZIPPER SPEEDWAY',
      laps: 3,
      roadHalfWidth: 84,
      theme: 'stadium',
      aiBaseSpeed: 1.00,
      points: [
        [-580, -340], [0, -380], [580, -340],
        [820, -140], [820, 160], [540, 360],
        [180, 260], [-180, 380], [-580, 340],
        [-820, 140], [-820, -140],
      ],
      hazards: [
        { type: 'zipper', t: 0.09, u: 0.0 },
        { type: 'zipper', t: 0.18, u: 0.0 },
        { type: 'oil', t: 0.31, u: 0.28 },
        { type: 'zipper', t: 0.45, u: -0.15 },
        { type: 'barrier', t: 0.56, u: 0.38 },
        { type: 'zipper', t: 0.69, u: 0.0 },
        { type: 'oil', t: 0.81, u: -0.25 },
        { type: 'zipper', t: 0.90, u: 0.0 },
      ],
      pickups: [
        { type: 'speed', t: 0.14, u: -0.46 },
        { type: 'rollcage', t: 0.26, u: -0.40 },
        { type: 'letter', t: 0.40, u: 0.44 },
        { type: 'bomb', t: 0.52, u: -0.40 },
        { type: 'turbo', t: 0.64, u: 0.42 },
        { type: 'missile', t: 0.77, u: 0.40 },
      ],
    },
    {
      id: 5,
      name: 'OIL REFINERY',
      laps: 4,
      roadHalfWidth: 78,
      theme: 'refinery',
      aiBaseSpeed: 1.03,
      points: [
        [-520, -420], [120, -440], [640, -380],
        [780, -140], [640, 100], [280, 60],
        [180, 320], [600, 460], [260, 660],
        [-240, 580], [-600, 400], [-740, 120],
        [-680, -200],
      ],
      hazards: [
        { type: 'oil', t: 0.12, u: 0.22 },
        { type: 'barrier', t: 0.22, u: -0.38 },
        { type: 'oil', t: 0.33, u: -0.22 },
        { type: 'zipper', t: 0.44, u: 0.0 },
        { type: 'oil', t: 0.56, u: 0.26 },
        { type: 'barrier', t: 0.66, u: 0.36 },
        { type: 'oil', t: 0.77, u: -0.20 },
        { type: 'zipper', t: 0.87, u: 0.0 },
      ],
      pickups: [
        { type: 'tires', t: 0.08, u: -0.44 },
        { type: 'missile', t: 0.18, u: 0.42 },
        { type: 'letter', t: 0.39, u: 0.44 },
        { type: 'ammo', t: 0.51, u: -0.40 },
        { type: 'rollcage', t: 0.61, u: -0.40 },
        { type: 'turbo', t: 0.72, u: 0.42 },
        { type: 'bomb', t: 0.83, u: 0.40 },
      ],
    },
    {
      id: 6,
      name: 'HARBOR CROSSING',
      laps: 4,
      roadHalfWidth: 78,
      theme: 'harbor',
      aiBaseSpeed: 1.06,
      points: [
        [-600, -360], [-80, -420], [480, -380],
        [760, -180], [720, 120], [420, 260],
        [80, 140], [-140, 320], [-480, 420],
        [-780, 240], [-780, -100],
      ],
      hazards: [
        { type: 'water', t: 0.10, u: -0.20 },
        { type: 'zipper', t: 0.20, u: 0.0 },
        { type: 'water', t: 0.33, u: 0.24 },
        { type: 'oil', t: 0.46, u: -0.22 },
        { type: 'barrier', t: 0.57, u: -0.38 },
        { type: 'water', t: 0.68, u: 0.20 },
        { type: 'zipper', t: 0.79, u: 0.0 },
        { type: 'water', t: 0.90, u: -0.22 },
      ],
      pickups: [
        { type: 'tires', t: 0.14, u: 0.44 },
        { type: 'speed', t: 0.27, u: -0.42 },
        { type: 'letter', t: 0.41, u: 0.45 },
        { type: 'missile', t: 0.53, u: 0.42 },
        { type: 'rollcage', t: 0.64, u: -0.40 },
        { type: 'ammo', t: 0.75, u: 0.40 },
        { type: 'star', t: 0.86, u: 0.42 },
      ],
    },
    {
      id: 7,
      name: 'ALPINE SWITCHBACK',
      laps: 4,
      roadHalfWidth: 76,
      theme: 'alpine',
      aiBaseSpeed: 1.09,
      points: [
        [-580, -440], [100, -460], [660, -380],
        [800, -120], [540, 80], [220, -40],
        [60, 200], [480, 320], [560, 560],
        [40, 620], [-460, 480], [-740, 240],
        [-740, -160],
      ],
      hazards: [
        { type: 'zipper', t: 0.08, u: 0.0 },
        { type: 'oil', t: 0.19, u: 0.25 },
        { type: 'water', t: 0.30, u: -0.24 },
        { type: 'barrier', t: 0.42, u: 0.36 },
        { type: 'oil', t: 0.52, u: -0.24 },
        { type: 'zipper', t: 0.63, u: 0.0 },
        { type: 'barrier', t: 0.74, u: -0.36 },
        { type: 'oil', t: 0.85, u: 0.24 },
      ],
      pickups: [
        { type: 'tires', t: 0.13, u: -0.44 },
        { type: 'bomb', t: 0.24, u: 0.40 },
        { type: 'letter', t: 0.36, u: 0.44 },
        { type: 'turbo', t: 0.48, u: -0.42 },
        { type: 'missile', t: 0.59, u: 0.42 },
        { type: 'rollcage', t: 0.70, u: 0.40 },
        { type: 'speed', t: 0.81, u: -0.42 },
      ],
    },
    {
      id: 8,
      name: 'PRO-AM FINALS',
      laps: 4,
      roadHalfWidth: 78,
      theme: 'finals',
      aiBaseSpeed: 1.13,
      points: [
        [-640, -420], [0, -460], [640, -420],
        [860, -180], [740, 120], [360, 100],
        [240, 320], [600, 480], [280, 660],
        [-280, 620], [-660, 440], [-840, 140],
        [-800, -180],
      ],
      hazards: [
        { type: 'zipper', t: 0.08, u: 0.0 },
        { type: 'oil', t: 0.17, u: -0.26 },
        { type: 'barrier', t: 0.26, u: 0.38 },
        { type: 'water', t: 0.36, u: 0.22 },
        { type: 'zipper', t: 0.46, u: 0.0 },
        { type: 'oil', t: 0.56, u: 0.24 },
        { type: 'barrier', t: 0.66, u: -0.38 },
        { type: 'zipper', t: 0.76, u: 0.0 },
        { type: 'oil', t: 0.85, u: -0.24 },
        { type: 'water', t: 0.92, u: 0.20 },
      ],
      pickups: [
        { type: 'speed', t: 0.12, u: 0.44 },
        { type: 'missile', t: 0.22, u: -0.42 },
        { type: 'letter', t: 0.32, u: -0.44 },
        { type: 'rollcage', t: 0.42, u: 0.42 },
        { type: 'turbo', t: 0.52, u: -0.42 },
        { type: 'ammo', t: 0.62, u: 0.42 },
        { type: 'tires', t: 0.72, u: -0.42 },
        { type: 'star', t: 0.82, u: 0.42 },
      ],
    },
  ];

  function catmullRom(p0, p1, p2, p3, t) {
    const t2 = t * t;
    const t3 = t2 * t;
    return [
      0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
      0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
    ];
  }

  // Deterministic pseudo-random for trackside props
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  class Track {
    constructor(def) {
      this.def = def;
      this.id = def.id;
      this.name = def.name;
      this.laps = def.laps;
      this.halfWidth = def.roadHalfWidth;
      this.theme = THEMES[def.theme] || THEMES.meadow;
      this.aiBaseSpeed = def.aiBaseSpeed;

      this._buildSpline(def.points);
      this._buildSpatialGrid();
      this._buildProps();
      this._renderOffscreen();
    }

    _buildSpline(ctrl) {
      const n = ctrl.length;
      const dense = [];
      const stepsPerSeg = 26;
      for (let i = 0; i < n; i++) {
        const p0 = ctrl[(i - 1 + n) % n];
        const p1 = ctrl[i];
        const p2 = ctrl[(i + 1) % n];
        const p3 = ctrl[(i + 2) % n];
        for (let s = 0; s < stepsPerSeg; s++) {
          dense.push(catmullRom(p0, p1, p2, p3, s / stepsPerSeg));
        }
      }
      // Compute arc lengths
      const cum = [0];
      for (let i = 1; i <= dense.length; i++) {
        const a = dense[i - 1];
        const b = dense[i % dense.length];
        cum.push(cum[i - 1] + Math.hypot(b[0] - a[0], b[1] - a[1]));
      }
      this.totalLength = cum[dense.length];

      // Resample at ~22 world-unit intervals for uniform geometry
      const sampleCount = Math.max(160, Math.round(this.totalLength / 22));
      this.samples = [];
      let j = 0;
      for (let k = 0; k < sampleCount; k++) {
        const target = (k / sampleCount) * this.totalLength;
        while (j < dense.length - 1 && cum[j + 1] < target) j++;
        const segLen = Math.max(0.0001, cum[j + 1] - cum[j]);
        const f = (target - cum[j]) / segLen;
        const a = dense[j];
        const b = dense[(j + 1) % dense.length];
        this.samples.push({
          x: a[0] + (b[0] - a[0]) * f,
          y: a[1] + (b[1] - a[1]) * f,
          s: target,
          t: k / sampleCount,
          tx: 1, ty: 0,
          nx: 0, ny: 1,
          curvature: 0,
        });
      }

      // Compute smooth tangents, normals, and curvature
      const m = this.samples.length;
      for (let i = 0; i < m; i++) {
        const prev = this.samples[(i - 1 + m) % m];
        const next = this.samples[(i + 1) % m];
        const dx = next.x - prev.x;
        const dy = next.y - prev.y;
        const len = Math.hypot(dx, dy) || 1;
        this.samples[i].tx = dx / len;
        this.samples[i].ty = dy / len;
        this.samples[i].nx = -this.samples[i].ty;
        this.samples[i].ny = this.samples[i].tx;
      }
      for (let i = 0; i < m; i++) {
        const a = this.samples[(i - 2 + m) % m];
        const b = this.samples[(i + 2) % m];
        const dot = Math.max(-1, Math.min(1, a.tx * b.tx + a.ty * b.ty));
        this.samples[i].curvature = Math.acos(dot);
      }

      // Align t=0 (Start/Finish line + starting grid behind it) onto the straightest section of the top straight
      let bestStart = 0;
      let bestScore = Infinity;
      const searchMax = Math.floor(m * 0.25);
      for (let i = 0; i < searchMax; i++) {
        let sumCurv = 0;
        // Grid sits ~4-5 samples behind i, and run-out is ~8 samples ahead of i
        for (let k = -6; k <= 8; k++) {
          sumCurv += this.samples[(i + k + m) % m].curvature;
        }
        if (sumCurv < bestScore) {
          bestScore = sumCurv;
          bestStart = i;
        }
      }
      if (bestStart > 0) {
        this.samples = this.samples.slice(bestStart).concat(this.samples.slice(0, bestStart));
        for (let k = 0; k < m; k++) {
          this.samples[k].s = (k / m) * this.totalLength;
          this.samples[k].t = k / m;
        }
      }

      // Bounding box in isometric coordinates
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const p of this.samples) {
        for (const side of [-1, 1]) {
          const wx = p.x + p.nx * side * (this.halfWidth + 24);
          const wy = p.y + p.ny * side * (this.halfWidth + 24);
          const iso = worldToIso(wx, wy);
          if (iso.x < minX) minX = iso.x;
          if (iso.x > maxX) maxX = iso.x;
          if (iso.y < minY) minY = iso.y;
          if (iso.y > maxY) maxY = iso.y;
        }
      }
      const pad = 260;
      this.isoMinX = Math.floor(minX - pad);
      this.isoMinY = Math.floor(minY - pad);
      this.isoWidth = Math.ceil(maxX - minX + pad * 2);
      this.isoHeight = Math.ceil(maxY - minY + pad * 2);
    }

    _buildSpatialGrid() {
      this.cellSize = 110;
      this.grid = new Map();
      const m = this.samples.length;
      for (let i = 0; i < m; i++) {
        const p = this.samples[i];
        const cx = Math.floor(p.x / this.cellSize);
        const cy = Math.floor(p.y / this.cellSize);
        for (let ox = -1; ox <= 1; ox++) {
          for (let oy = -1; oy <= 1; oy++) {
            const key = `${cx + ox},${cy + oy}`;
            let arr = this.grid.get(key);
            if (!arr) {
              arr = [];
              this.grid.set(key, arr);
            }
            arr.push(i);
          }
        }
      }
    }

    // Returns nearest centerline point, signed lateral offset, tangent, normal, arc-length s
    sampleAtT(t, u = 0) {
      const m = this.samples.length;
      const wrapped = ((t % 1) + 1) % 1;
      const ft = wrapped * m;
      const i0 = Math.floor(ft) % m;
      const i1 = (i0 + 1) % m;
      const f = ft - Math.floor(ft);
      const a = this.samples[i0];
      const b = this.samples[i1];
      const cx = a.x + (b.x - a.x) * f;
      const cy = a.y + (b.y - a.y) * f;
      let tx = a.tx + (b.tx - a.tx) * f;
      let ty = a.ty + (b.ty - a.ty) * f;
      const tl = Math.hypot(tx, ty) || 1;
      tx /= tl; ty /= tl;
      const nx = -ty, ny = tx;
      const lat = u * this.halfWidth;
      return {
        x: cx + nx * lat,
        y: cy + ny * lat,
        cx, cy, tx, ty, nx, ny,
        s: wrapped * this.totalLength,
        t: wrapped,
        angle: Math.atan2(ty, tx),
      };
    }

    nearestPoint(wx, wy) {
      const cx = Math.floor(wx / this.cellSize);
      const cy = Math.floor(wy / this.cellSize);
      let candidates = this.grid.get(`${cx},${cy}`);
      const m = this.samples.length;

      let bestIdx = 0;
      let bestDistSq = Infinity;

      if (candidates && candidates.length) {
        for (let k = 0; k < candidates.length; k++) {
          const i = candidates[k];
          const p = this.samples[i];
          const dx = wx - p.x;
          const dy = wy - p.y;
          const d2 = dx * dx + dy * dy;
          if (d2 < bestDistSq) {
            bestDistSq = d2;
            bestIdx = i;
          }
        }
      } else {
        for (let i = 0; i < m; i++) {
          const p = this.samples[i];
          const dx = wx - p.x;
          const dy = wy - p.y;
          const d2 = dx * dx + dy * dy;
          if (d2 < bestDistSq) {
            bestDistSq = d2;
            bestIdx = i;
          }
        }
      }

      // Refine projection onto adjacent segments
      const p = this.samples[bestIdx];
      const pNext = this.samples[(bestIdx + 1) % m];
      const pPrev = this.samples[(bestIdx - 1 + m) % m];

      const proj = (a, b, idxA) => {
        const abx = b.x - a.x;
        const aby = b.y - a.y;
        const ab2 = abx * abx + aby * aby || 1;
        const f = Math.max(0, Math.min(1, ((wx - a.x) * abx + (wy - a.y) * aby) / ab2));
        const px = a.x + abx * f;
        const py = a.y + aby * f;
        const dx = wx - px;
        const dy = wy - py;
        const d2 = dx * dx + dy * dy;
        const len = Math.sqrt(ab2);
        const tx = abx / len;
        const ty = aby / len;
        const nx = -ty;
        const ny = tx;
        const lateral = dx * nx + dy * ny;
        const segS = a.s + len * f;
        return { d2, px, py, tx, ty, nx, ny, lateral, s: segS % this.totalLength, idx: idxA };
      };

      const r1 = proj(p, pNext, bestIdx);
      const r2 = proj(pPrev, p, (bestIdx - 1 + m) % m);
      const best = r1.d2 <= r2.d2 ? r1 : r2;
      return {
        x: best.px,
        y: best.py,
        tx: best.tx,
        ty: best.ty,
        nx: best.nx,
        ny: best.ny,
        lateral: best.lateral,
        dist: Math.sqrt(best.d2),
        s: best.s,
        t: best.s / this.totalLength,
        curvature: this.samples[bestIdx].curvature,
      };
    }

    _buildProps() {
      const rand = mulberry32(this.id * 9187 + 42);
      this.props = [];
      // Place authentic NES pixel props safely outside the track margins
      const m = this.samples.length;
      for (let i = 0; i < m; i += 4) {
        const p = this.samples[i];
        for (const side of [-1, 1]) {
          if (rand() > 0.58) continue;
          const distOut = this.halfWidth + 52 + rand() * 95;
          const wx = p.x + p.nx * side * distOut;
          const wy = p.y + p.ny * side * distOut;
          const check = this.nearestPoint(wx, wy);
          if (check.dist < this.halfWidth + 44) continue;
          const iso = worldToIso(wx, wy);
          this.props.push({
            wx, wy,
            sx: iso.x,
            sy: iso.y,
            kind: this.theme.propType,
            variant: Math.floor(rand() * 3),
          });
        }
      }
      this.props.sort((a, b) => a.sy - b.sy);
    }

    _renderOffscreen() {
      const canvas = document.createElement('canvas');
      canvas.width = this.isoWidth;
      canvas.height = this.isoHeight;
      const ctx = canvas.getContext('2d');
      ctx.imageSmoothingEnabled = false;

      const ox = -this.isoMinX;
      const oy = -this.isoMinY;
      const th = this.theme;

      // 1. Tiled NES pixel-art ground pattern
      const tile = document.createElement('canvas');
      tile.width = 16;
      tile.height = 16;
      const tctx = tile.getContext('2d');
      tctx.fillStyle = th.groundA;
      tctx.fillRect(0, 0, 16, 16);
      tctx.fillStyle = th.groundB;
      // Subtle isometric diamond dither pattern
      for (let y = 0; y < 16; y += 4) {
        for (let x = 0; x < 16; x += 4) {
          if (((x + y) / 4) % 2 === 0) {
            tctx.fillRect(x, y, 2, 2);
          }
        }
      }
      tctx.fillStyle = th.groundSpeck;
      tctx.fillRect(3, 2, 2, 1);
      tctx.fillRect(11, 10, 2, 1);
      tctx.fillRect(7, 14, 1, 1);

      ctx.fillStyle = ctx.createPattern(tile, 'repeat');
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      const m = this.samples.length;
      const leftPts = [];
      const rightPts = [];
      const outerL = [];
      const outerR = [];

      const curbW = 10;
      for (let i = 0; i < m; i++) {
        const p = this.samples[i];
        const lx = p.x + p.nx * this.halfWidth;
        const ly = p.y + p.ny * this.halfWidth;
        const rx = p.x - p.nx * this.halfWidth;
        const ry = p.y - p.ny * this.halfWidth;
        const olx = p.x + p.nx * (this.halfWidth + curbW);
        const oly = p.y + p.ny * (this.halfWidth + curbW);
        const orx = p.x - p.nx * (this.halfWidth + curbW);
        const ory = p.y - p.ny * (this.halfWidth + curbW);

        const il = worldToIso(lx, ly);
        const ir = worldToIso(rx, ry);
        const iol = worldToIso(olx, oly);
        const ior = worldToIso(orx, ory);

        leftPts.push({ x: il.x + ox, y: il.y + oy });
        rightPts.push({ x: ir.x + ox, y: ir.y + oy });
        outerL.push({ x: iol.x + ox, y: iol.y + oy });
        outerR.push({ x: ior.x + ox, y: ior.y + oy });
      }

      const drawQuad = (a, b, c, d, color) => {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.lineTo(c.x, c.y);
        ctx.lineTo(d.x, d.y);
        ctx.closePath();
        ctx.fill();
      };

      // 2. Elevated 3D track embankment shadow + wall thickness (8px vertical drop)
      const dropY = 9;
      for (let i = 0; i < m; i++) {
        const n = (i + 1) % m;
        // Ground drop shadow
        drawQuad(
          { x: outerL[i].x + 2, y: outerL[i].y + dropY + 4 },
          { x: outerL[n].x + 2, y: outerL[n].y + dropY + 4 },
          { x: outerR[n].x + 2, y: outerR[n].y + dropY + 4 },
          { x: outerR[i].x + 2, y: outerR[i].y + dropY + 4 },
          'rgba(0,0,0,0.34)'
        );
      }
      for (let i = 0; i < m; i++) {
        const n = (i + 1) % m;
        // Concrete embankment skirt
        drawQuad(
          { x: outerL[i].x, y: outerL[i].y + dropY },
          { x: outerL[n].x, y: outerL[n].y + dropY },
          { x: outerR[n].x, y: outerR[n].y + dropY },
          { x: outerR[i].x, y: outerR[i].y + dropY },
          th.wallSide
        );
        // Side faces of outer curbs
        drawQuad(outerL[i], outerL[n], { x: outerL[n].x, y: outerL[n].y + dropY }, { x: outerL[i].x, y: outerL[i].y + dropY }, th.wallSide);
        drawQuad(outerR[i], outerR[n], { x: outerR[n].x, y: outerR[n].y + dropY }, { x: outerR[i].x, y: outerR[i].y + dropY }, th.wallSide);
      }

      // 3. Asphalt base slab
      for (let i = 0; i < m; i++) {
        const n = (i + 1) % m;
        drawQuad(outerL[i], outerL[n], outerR[n], outerR[i], th.roadEdge);
      }
      for (let i = 0; i < m; i++) {
        const n = (i + 1) % m;
        drawQuad(leftPts[i], leftPts[n], rightPts[n], rightPts[i], th.road);
      }

      // 4. Subtle pixel asphalt grain & dashed racing center line
      ctx.fillStyle = th.roadLine;
      for (let i = 0; i < m; i += 2) {
        const a = this.samples[i];
        const b = this.samples[(i + 1) % m];
        const ia = worldToIso(a.x, a.y);
        const ib = worldToIso(b.x, b.y);
        ctx.strokeStyle = th.roadLine;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(ia.x + ox, ia.y + oy);
        ctx.lineTo(ib.x + ox, ib.y + oy);
        ctx.stroke();
      }

      // 5. Crisp alternating red/white (or theme) NES pixel curbs along both sides
      for (let i = 0; i < m; i++) {
        const n = (i + 1) % m;
        const col = (Math.floor(i / 2) % 2 === 0) ? th.curbA : th.curbB;
        drawQuad(outerL[i], outerL[n], leftPts[n], leftPts[i], col);
        drawQuad(rightPts[i], rightPts[n], outerR[n], outerR[i], col);
      }

      // Crisp 1px dark outline along inner/outer curb seams
      ctx.strokeStyle = '#181a22';
      ctx.lineWidth = 1.5;
      for (const pts of [outerL, outerR, leftPts, rightPts]) {
        ctx.beginPath();
        for (let i = 0; i <= m; i++) {
          const pt = pts[i % m];
          if (i === 0) ctx.moveTo(pt.x, pt.y);
          else ctx.lineTo(pt.x, pt.y);
        }
        ctx.stroke();
      }

      // 6. Checkered Start / Finish Line at t = 0
      const sf = this.samples[0];
      const rows = 2;
      const cols = 10;
      const depth = 11;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const u0 = -1 + (c / cols) * 2;
          const u1 = -1 + ((c + 1) / cols) * 2;
          const d0 = (r - 1) * depth;
          const d1 = r * depth;
          const corner = (u, d) => {
            const wx = sf.x + sf.nx * u * this.halfWidth + sf.tx * d;
            const wy = sf.y + sf.ny * u * this.halfWidth + sf.ty * d;
            const iso = worldToIso(wx, wy);
            return { x: iso.x + ox, y: iso.y + oy };
          };
          drawQuad(
            corner(u0, d0), corner(u1, d0),
            corner(u1, d1), corner(u0, d1),
            ((r + c) % 2 === 0) ? '#f8f8fc' : '#161820'
          );
        }
      }

      // 7. Starting grid brackets slightly behind start line
      ctx.strokeStyle = '#fcf8f0';
      ctx.lineWidth = 2;
      const gridSlots = [
        { back: -44, u: -0.45 },
        { back: -44, u: 0.45 },
        { back: -86, u: -0.45 },
        { back: -86, u: 0.45 },
      ];
      for (const slot of gridSlots) {
        const pMid = this.sampleAtT(1 + slot.back / this.totalLength, slot.u);
        const w = 18;
        const pL = worldToIso(pMid.x + pMid.nx * w + pMid.tx * 14, pMid.y + pMid.ny * w + pMid.ty * 14);
        const pR = worldToIso(pMid.x - pMid.nx * w + pMid.tx * 14, pMid.y - pMid.ny * w + pMid.ty * 14);
        const pLb = worldToIso(pMid.x + pMid.nx * w - pMid.tx * 4, pMid.y + pMid.ny * w - pMid.ty * 4);
        const pRb = worldToIso(pMid.x - pMid.nx * w - pMid.tx * 4, pMid.y - pMid.ny * w - pMid.ty * 4);
        ctx.beginPath();
        ctx.moveTo(pLb.x + ox, pLb.y + oy);
        ctx.lineTo(pL.x + ox, pL.y + oy);
        ctx.lineTo(pR.x + ox, pR.y + oy);
        ctx.lineTo(pRb.x + ox, pRb.y + oy);
        ctx.stroke();
      }

      // 8. Roadside NES pixel props (trees, cacti, tire stacks, stadium lamps)
      for (const prop of this.props) {
        this._drawProp(ctx, Math.round(prop.sx + ox), Math.round(prop.sy + oy), prop.kind, prop.variant);
      }

      this.canvas = canvas;
    }

    _drawProp(ctx, x, y, kind, variant) {
      // Ground shadow
      ctx.fillStyle = 'rgba(0,0,0,0.32)';
      ctx.fillRect(x - 10, y - 2, 22, 6);

      if (kind === 'pine' || kind === 'snowpine') {
        const trunk = '#5c3418';
        const cDark = kind === 'snowpine' ? '#245848' : '#10441c';
        const cMid = kind === 'snowpine' ? '#387c64' : '#1e6e28';
        const cHi = kind === 'snowpine' ? '#eaf4fc' : '#40a838';
        ctx.fillStyle = '#101418';
        ctx.fillRect(x - 4, y - 6, 8, 8);
        ctx.fillStyle = trunk;
        ctx.fillRect(x - 3, y - 5, 6, 6);

        // 3 chunky NES pine tiers
        const tiers = [
          { y: -14, w: 22, h: 9 },
          { y: -22, w: 16, h: 9 },
          { y: -29, w: 10, h: 8 },
        ];
        for (const t of tiers) {
          ctx.fillStyle = '#0e1810';
          ctx.fillRect(x - t.w / 2 - 1, y + t.y - 1, t.w + 2, t.h + 2);
          ctx.fillStyle = cDark;
          ctx.fillRect(x - t.w / 2, y + t.y, t.w, t.h);
          ctx.fillStyle = cMid;
          ctx.fillRect(x - t.w / 2 + 2, y + t.y, t.w - 4, t.h - 2);
          ctx.fillStyle = cHi;
          ctx.fillRect(x - t.w / 2 + 3, y + t.y, t.w - 7, 3);
        }
      } else if (kind === 'cactus') {
        ctx.fillStyle = '#101c10';
        ctx.fillRect(x - 5, y - 24, 10, 26);
        ctx.fillRect(x - 12, y - 18, 8, 6);
        ctx.fillRect(x - 12, y - 23, 5, 8);
        ctx.fillRect(x + 4, y - 15, 8, 6);
        ctx.fillRect(x + 7, y - 21, 5, 9);

        ctx.fillStyle = '#288030';
        ctx.fillRect(x - 4, y - 23, 8, 24);
        ctx.fillRect(x - 11, y - 17, 7, 4);
        ctx.fillRect(x - 11, y - 22, 3, 7);
        ctx.fillRect(x + 4, y - 14, 7, 4);
        ctx.fillRect(x + 8, y - 20, 3, 8);

        ctx.fillStyle = '#50b848';
        ctx.fillRect(x - 2, y - 22, 3, 22);
      } else if (kind === 'tires') {
        const cols = variant % 2 === 0 ? ['#e82818', '#f4f4f8', '#e82818'] : ['#282c34', '#3c404c', '#282c34'];
        for (let k = 0; k < 3; k++) {
          const ty = y - 6 - k * 6;
          ctx.fillStyle = '#101218';
          ctx.fillRect(x - 10, ty - 1, 20, 8);
          ctx.fillStyle = cols[k];
          ctx.fillRect(x - 9, ty, 18, 6);
          ctx.fillStyle = 'rgba(0,0,0,0.28)';
          ctx.fillRect(x - 9, ty + 4, 18, 2);
        }
      } else {
        // Stadium / Harbor lamp post
        ctx.fillStyle = '#141820';
        ctx.fillRect(x - 3, y - 34, 6, 36);
        ctx.fillStyle = '#98a0b4';
        ctx.fillRect(x - 2, y - 33, 4, 34);
        ctx.fillStyle = '#141820';
        ctx.fillRect(x - 8, y - 38, 16, 7);
        ctx.fillStyle = '#fcf070';
        ctx.fillRect(x - 6, y - 36, 12, 4);
      }
    }
  }

  global.RCTracks = {
    ISO_X,
    ISO_Y,
    worldToIso,
    isoToWorld,
    TRACK_DEFS,
    Track,
  };
})(window);

/* ============================================================
   Pip3D — rigged 3D Pip for Pip Hunt (needs three.js r128 as window.THREE)

   Skeleton (Pip units, feet at y=0, head centre at y≈0.84, ~1.1 tall):
     root (feet) ─ hips ─ spine ─ chest ─ neck ─ head ─ hoodTip
                   │              ├─ armPos (upper) ─ fore ─ hand     (+x side)
                   │              └─ armNeg (upper) ─ fore ─ hand     (−x side)
                   ├─ legPos (thigh) ─ shin ─ foot
                   └─ legNeg (thigh) ─ shin ─ foot
   Body parts are rigid meshes hung on bones, so posing = rotating bones.

   Hiding: every Pip lives in a "spot frame" placed at the hiding edge,
   facing the camera. An invisible cover plane (depth only, no colour)
   sits slightly in front of Pip on the cover side of the edge, so the
   GPU hides exactly the parts that are behind the cover. Leaning out
   reveals more of him; the near hand is IK-placed on the front of the
   edge so he grips it.
   ============================================================ */
(function () {
  'use strict';
  const T = window.THREE;
  if (!T) return;
  const D2R = Math.PI / 180;
  const HEAD_Y = 0.84;

  // Tunable pose numbers. The Pose lab edits these live and can copy them out.
  const POSE = {
    occGap: 0.1,          // cover plane distance in front of the spot plane
    shadow: 0.22,         // darkness of the gap shadow next to the edge
    v: {                  // peeking past a vertical edge
      behindX: 0.19,      // how far behind the edge his feet stand (lower = more of his face shows)
      depth: -0.16,       // how far behind the spot plane his body is
      rootTilt: 0.16,     // whole-body lean toward the open side (rad at lean=1)
      spine: 0.22, chest: 0.26, neck: 0.2, head: 0.12,
      bodyYaw: 0.5,       // body turned toward the open side
      headYaw: 0.35,      // head turned back toward the viewer (before face-the-viewer)
      faceCam: 0.9,       // 0 = head follows body, 1 = face looks straight at the camera
      headRoll: 0.22,     // cute head tilt toward the open side
      gripY: -0.27,       // where the near hand grips the edge (relative to head; lower keeps it off his face)
      gripIn: 0.035,      // how far the fingers wrap past the edge
      farArm: 0.35        // far arm raised a little
    },
    h: {                  // peeking over a ledge
      depth: -0.16,
      sink: 0.5,          // how far below the ledge his head starts
      rise: 0.48,         // how far he rises at lean=1
      bodyLean: 0.15,     // leaning forward onto the ledge
      headPitch: -0.12,
      faceCam: 0.9,
      gripX: 0.2, gripY: 0.015
    }
  };

  const PARTS = ['hood', 'head', 'eyes', 'scarf', 'body', 'armNear', 'handNear', 'armFar', 'handFar', 'legs'];

  // Phong shades per pixel (Lambert in r128 shades per vertex, which looks faceted)
  function mat(c, o) { return new T.MeshPhongMaterial(Object.assign({ color: c, shininess: 6, specular: 0x161616 }, o)); }
  const MATS = {
    hood: mat(0x36a86a), hoodDark: mat(0x1f6b40, { side: T.BackSide }), hoodRim: mat(0x3fb876),
    skin: mat(0xf2c9a5, { shininess: 14, specular: 0x222222 }), scarf: mat(0xff8a3d),
    white: mat(0xffffff, { shininess: 60, specular: 0x444444 }), black: new T.MeshBasicMaterial({ color: 0x1b1410 }),
    shine: new T.MeshBasicMaterial({ color: 0xffffff }), mouth: new T.MeshBasicMaterial({ color: 0x7a3b2e }),
    pants: mat(0x6b4a33), boots: mat(0x3a2a20), cheek: mat(0xf09a9a, { transparent: true, opacity: 0.65 })
  };

  // tapered, gently curved hood tip: a lathe whose upper part bends backwards
  function hoodTipGeometry() {
    const pts = [], n = 18, len = 0.32, r0 = 0.088;
    for (let i = 0; i <= n; i++) {
      const t = i / n;
      pts.push(new T.Vector2(Math.max(0.0005, r0 * Math.pow(1 - t, 1.25) * (1 + 0.15 * Math.sin(t * Math.PI))), -0.05 + t * len));
    }
    const g = new T.LatheGeometry(pts, 28), p = g.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const t = (p.getY(i) + 0.05) / len;
      p.setZ(i, p.getZ(i) - 0.075 * t * t);
    }
    g.computeVertexNormals();
    return g;
  }

  // soft tapered limb hanging from y=0 to y=-len, with round ends that cover the joints
  function limbGeometry(rTop, rBot, len, bulge) {
    const pts = [], C = 8, S = 12;
    for (let i = 0; i <= C; i++) { const a = -Math.PI / 2 + (i / C) * Math.PI / 2; pts.push(new T.Vector2(Math.max(0.0005, rBot * Math.cos(a)), -len + rBot * Math.sin(a))); }
    for (let i = 1; i < S; i++) { const t = i / S; pts.push(new T.Vector2(rBot + (rTop - rBot) * t + (bulge || 0) * Math.sin(t * Math.PI), -len + len * t)); }
    for (let i = 0; i <= C; i++) { const a = (i / C) * Math.PI / 2; pts.push(new T.Vector2(Math.max(0.0005, rTop * Math.cos(a)), rTop * Math.sin(a))); }
    return new T.LatheGeometry(pts, 24);
  }

  function buildRig() {
    const bones = {}, parts = {};
    const B = (name, parent, x, y, z) => { const b = new T.Bone(); b.name = name; b.position.set(x, y, z); if (parent) parent.add(b); bones[name] = b; b.userData.rest = b.position.clone(); return b; };
    const add = (part, bone, geo, m, x, y, z, sx, sy, sz) => {
      const mesh = new T.Mesh(geo, m); mesh.position.set(x || 0, y || 0, z || 0);
      if (sx) mesh.scale.set(sx, sy, sz);
      mesh.userData.part = part; bone.add(mesh);
      (parts[part] = parts[part] || []).push(mesh); return mesh;
    };
    const root = B('root', null, 0, 0, 0);
    const hips = B('hips', root, 0, 0.36, 0);
    const spine = B('spine', hips, 0, 0.12, 0);
    const chest = B('chest', spine, 0, 0.12, 0);
    const neck = B('neck', chest, 0, 0.1, 0);
    const head = B('head', neck, 0, 0.02, 0);
    const tip = B('hoodTip', head, 0, 0.25, -0.1);
    const sph = new T.SphereGeometry(1, 32, 24);

    // body
    add('body', hips, sph, MATS.pants, 0, 0, 0, 0.16, 0.11, 0.13);
    add('body', spine, sph, MATS.hood, 0, 0.05, 0, 0.18, 0.24, 0.15);
    // scarf
    const scarf = add('scarf', chest, new T.TorusGeometry(0.11, 0.045, 24, 64), MATS.scarf, 0, 0.1, 0);
    scarf.rotation.x = Math.PI / 2;
    // soft flattened tail that widens toward its end, tied on with a round knot
    const tail = add('scarf', chest, limbGeometry(0.03, 0.04, 0.14, 0.002), MATS.scarf, 0.07, 0.07, 0.125, 1, 1, 0.38);
    tail.rotation.set(-0.12, 0, 0.15);
    add('scarf', chest, new T.SphereGeometry(1, 24, 18), MATS.scarf, 0.07, 0.08, 0.135, 0.042, 0.038, 0.03);
    // head
    add('head', head, new T.SphereGeometry(0.15, 40, 30), MATS.skin, 0, 0.12, 0);
    // round button nose, slightly egg-shaped
    add('head', head, new T.SphereGeometry(0.034, 20, 16), MATS.skin, 0, 0.1, 0.148, 1, 0.92, 0.85);
    // soft blush: flat discs lying on the cheeks
    for (const cx of [-1, 1]) {
      const c = add('head', head, new T.SphereGeometry(0.03, 18, 12), MATS.cheek, cx * 0.086, 0.088, 0.118, 1, 0.75, 0.3);
      c.rotation.y = cx * 0.62;
    }
    // small smile
    const mouth = add('head', head, new T.TorusGeometry(0.03, 0.0065, 8, 24, Math.PI), MATS.mouth, 0, 0.062, 0.137);
    mouth.rotation.set(-0.45, 0, Math.PI);
    const eyes = [];
    for (const ex of [-0.055, 0.055]) {
      const e = add('eyes', head, new T.SphereGeometry(0.042, 24, 18), MATS.white, ex, 0.145, 0.125);
      const pu = new T.Mesh(new T.SphereGeometry(0.024, 18, 14), MATS.black); pu.position.set(0, 0, 0.034); pu.scale.set(1, 1.08, 0.5);
      const sh = new T.Mesh(new T.SphereGeometry(0.0075, 10, 8), MATS.shine); sh.position.set(0.009, 0.011, 0.043);
      for (const m of [pu, sh]) { m.userData.part = 'eyes'; e.add(m); parts.eyes.push(m); }
      eyes.push(e);
    }
    // hood: a smooth cap over top and back of the head (green outside, darker inside),
    // a rolled rim around the face opening, and a tapered, curved tip
    const capGeo = new T.SphereGeometry(0.172, 48, 32, 0, Math.PI * 2, 0, Math.PI * 0.6);
    const hood = add('hood', head, capGeo, MATS.hood, 0, 0.13, -0.01);
    hood.rotation.x = -0.55;
    const inner = new T.Mesh(capGeo, MATS.hoodDark); inner.scale.setScalar(0.985);
    const ry = 0.172 * Math.cos(Math.PI * 0.6), rr = 0.172 * Math.sin(Math.PI * 0.6);
    const rim = new T.Mesh(new T.TorusGeometry(rr, 0.021, 14, 64), MATS.hoodRim);
    rim.position.y = ry; rim.rotation.x = Math.PI / 2;
    for (const m of [inner, rim]) { m.userData.part = 'hood'; hood.add(m); parts.hood.push(m); }
    add('hood', tip, hoodTipGeometry(), MATS.hood, 0, 0, 0);
    add('hood', tip, new T.SphereGeometry(0.038, 18, 14), MATS.hoodRim, 0, 0.27, -0.075);
    // arms: upper arm bone at the shoulder
    const arm = (side) => {
      const sg = side === 'Pos' ? 1 : -1;
      const up = B('arm' + side, chest, sg * 0.165, 0.04, 0);
      const fore = B('fore' + side, up, 0, -0.16, 0);
      const hand = B('hand' + side, fore, 0, -0.15, 0);
      add('arm' + side, up, limbGeometry(0.05, 0.043, 0.16, 0.004), MATS.hood);
      add('arm' + side, fore, limbGeometry(0.043, 0.038, 0.14, 0.004), MATS.hood);
      // rolled sleeve cuff, then a mitten with a thumb
      const cuff = add('arm' + side, fore, new T.TorusGeometry(0.038, 0.012, 12, 32), MATS.hoodRim, 0, -0.135, 0);
      cuff.rotation.x = Math.PI / 2;
      add('hand' + side, hand, new T.SphereGeometry(0.05, 28, 20), MATS.skin, 0, -0.024, 0, 0.92, 1.08, 0.8);
      const thumb = add('hand' + side, hand, limbGeometry(0.018, 0.015, 0.035), MATS.skin, -sg * 0.036, -0.004, 0.012);
      thumb.rotation.z = -sg * 0.75;
    };
    arm('Pos'); arm('Neg');
    // legs
    for (const side of ['Pos', 'Neg']) {
      const sg = side === 'Pos' ? 1 : -1;
      const th = B('leg' + side, hips, sg * 0.08, -0.02, 0);
      const sh = B('shin' + side, th, 0, -0.17, 0);
      const ft = B('foot' + side, sh, 0, -0.16, 0);
      add('legs', th, limbGeometry(0.06, 0.05, 0.17, 0.005), MATS.pants);
      add('legs', sh, limbGeometry(0.05, 0.044, 0.13, 0.004), MATS.pants);
      // round boot: ankle shaft with a soft collar, and a rounded toe
      add('legs', ft, limbGeometry(0.052, 0.05, 0.02), MATS.boots, 0, 0.03, 0);
      const collar = add('legs', ft, new T.TorusGeometry(0.05, 0.012, 12, 32), MATS.boots, 0, 0.06, 0);
      collar.rotation.x = Math.PI / 2;
      add('legs', ft, new T.SphereGeometry(1, 28, 20), MATS.boots, 0, -0.002, 0.04, 0.058, 0.04, 0.098);
    }
    root.updateMatrixWorld(true);
    return { root, bones, parts, eyes };
  }

  // ---------- IK (cyclic coordinate descent) ----------
  const _v1 = new T.Vector3(), _v2 = new T.Vector3(), _q = new T.Quaternion(), _qj = new T.Quaternion(), _ql = new T.Quaternion();
  function ccd(chain, target, iters) {
    const eff = chain[chain.length - 1];
    for (let it = 0; it < (iters || 10); it++) {
      for (let i = chain.length - 2; i >= 0; i--) {
        const j = chain[i];
        const jp = _v1.setFromMatrixPosition(j.matrixWorld);
        const ep = _v2.setFromMatrixPosition(eff.matrixWorld);
        const toE = ep.sub(jp).normalize();
        const toT = target.clone().sub(jp).normalize();
        _q.setFromUnitVectors(toE, toT);
        j.getWorldQuaternion(_qj);
        _ql.copy(_qj).invert().multiply(_q).multiply(_qj);
        j.quaternion.multiply(_ql);
        j.updateMatrixWorld(true);
      }
    }
  }

  // ---------- one hiding Pip (spot frame + cover + rig) ----------
  function shadowTexture() {
    const c = document.createElement('canvas'); c.width = 64; c.height = 4;
    const g = c.getContext('2d'), gr = g.createLinearGradient(0, 0, 64, 0);
    gr.addColorStop(0, 'rgba(0,0,0,1)'); gr.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = gr; g.fillRect(0, 0, 64, 4);
    return new T.CanvasTexture(c);
  }
  const SHADOW_TEX = shadowTexture();
  const OCC_HIDDEN = new T.MeshBasicMaterial({ colorWrite: false });
  const OCC_SHOW = new T.MeshBasicMaterial({ color: 0x3aa0ff, transparent: true, opacity: 0.28 });
  const OCC_XRAY = new T.MeshBasicMaterial({ color: 0x3aa0ff, transparent: true, opacity: 0.45, depthWrite: false });

  function makeInstance(scene) {
    const frame = new T.Group();
    const rig = buildRig(); frame.add(rig.root);
    const occ = new T.Mesh(new T.PlaneGeometry(40, 40), OCC_HIDDEN); occ.renderOrder = -1; frame.add(occ);
    const shMat = new T.MeshBasicMaterial({ map: SHADOW_TEX, transparent: true, depthWrite: false, opacity: POSE.shadow });
    const shadow = new T.Mesh(new T.PlaneGeometry(1, 1), shMat); shadow.renderOrder = -2; frame.add(shadow);
    const skel = new T.SkeletonHelper(rig.root); skel.visible = false; skel.material.linewidth = 2;
    scene.add(frame); scene.add(skel);
    return { frame, rig, occ, shadow, skel, it: null };
  }

  function resetRig(r) {
    for (const k in r.bones) { const b = r.bones[k]; b.quaternion.identity(); b.position.copy(b.userData.rest); }
    r.bones.armPos.rotation.z = 0.2; r.bones.armNeg.rotation.z = -0.2;
  }

  const _ax = new T.Vector3(), _qa = new T.Quaternion(), _qb = new T.Quaternion();
  function pose(ins, it) {
    const r = ins.rig, Bn = r.bones, o = it.o, s = it.s || 1, lean = Math.max(0, it.lean), t = it.t || 0;
    resetRig(r);
    const nearSide = s > 0 ? 'Neg' : 'Pos', farSide = s > 0 ? 'Pos' : 'Neg';
    if (o === 'v') {
      const P = POSE.v;
      r.root.position.set(s * P.behindX, -HEAD_Y, P.depth);
      r.root.rotation.z = s * P.rootTilt * lean;
      const yaw = -s * P.bodyYaw;
      Bn.hips.rotation.y = yaw;
      // bend axis = spot-frame z seen from inside the yawed hips
      _ax.set(-Math.sin(yaw), 0, Math.cos(yaw)).normalize();
      Bn.spine.quaternion.setFromAxisAngle(_ax, s * P.spine * lean);
      Bn.chest.quaternion.setFromAxisAngle(_ax, s * P.chest * lean);
      Bn.neck.quaternion.setFromAxisAngle(_ax, s * P.neck * lean);
      _qa.setFromAxisAngle(_ax, s * P.head * lean);
      _qb.setFromAxisAngle(new T.Vector3(0, 1, 0), s * P.headYaw);
      Bn.head.quaternion.copy(_qa).multiply(_qb);
      Bn['arm' + farSide].rotation.z = (farSide === 'Pos' ? 1 : -1) * (0.2 + P.farArm);
      Bn.hoodTip.rotation.set(-0.38 + 0.08 * Math.sin(t * 3), 0, s * 0.35 * lean);
    } else {
      const P = POSE.h;
      r.root.position.set(0, -HEAD_Y - P.sink + P.rise * lean, P.depth);
      Bn.spine.rotation.x = P.bodyLean * lean;
      Bn.head.rotation.x = P.headPitch;
      Bn.hoodTip.rotation.set(-0.48 + 0.08 * Math.sin(t * 3), 0, 0.1);
    }
    // eyes: blink / scared
    const es = it.scared ? 1.3 : 1;
    for (const e of r.eyes) e.scale.set(es, it.blink ? 0.12 : es, es);
    ins.frame.updateMatrixWorld(true);
    // face the viewer: the camera sits at the world origin
    if (o === 'v') faceCamera(ins, POSE.v.faceCam, s * POSE.v.headRoll * lean);
    else faceCamera(ins, POSE.h.faceCam, 0);
    // hands grip the front of the edge
    const gz = POSE.occGap + 0.03;
    const grip = (side, x, y) => {
      const target = ins.frame.localToWorld(new T.Vector3(x, y, gz));
      ccd([Bn['arm' + side], Bn['fore' + side], Bn['hand' + side]], target, 12);
    };
    if (it.grip !== false && lean > 0.12) {
      if (o === 'v') grip(nearSide, -s * POSE.v.gripIn, POSE.v.gripY);
      else { grip('Neg', -POSE.h.gripX, POSE.h.gripY); grip('Pos', POSE.h.gripX, POSE.h.gripY); }
    }
  }

  // Turn the head so its front (+z) points at the camera, keeping the spot's "up" as up.
  const CAM_POS = new T.Vector3(0, 0, 0), _m = new T.Matrix4(), _hp = new T.Vector3(), _up = new T.Vector3();
  const _want = new T.Quaternion(), _cur = new T.Quaternion(), _par = new T.Quaternion(), _roll = new T.Quaternion(), _zAx = new T.Vector3(0, 0, 1);
  function faceCamera(ins, amount, roll) {
    if (!amount) return;
    const head = ins.rig.bones.head;
    _hp.setFromMatrixPosition(head.matrixWorld);
    _up.set(0, 1, 0).transformDirection(ins.frame.matrixWorld);
    _m.lookAt(CAM_POS, _hp, _up);                 // z axis = from head toward camera
    _want.setFromRotationMatrix(_m);
    if (roll) _want.multiply(_roll.setFromAxisAngle(_zAx, roll));
    head.getWorldQuaternion(_cur);
    _cur.slerp(_want, Math.min(1, amount));
    head.parent.getWorldQuaternion(_par);
    head.quaternion.copy(_par.invert().multiply(_cur));
    head.updateMatrixWorld(true);
  }

  function place(ins, it, W, H, fD) {
    const D = 3;
    const f = ins.frame;
    f.position.set((it.X - W / 2) / fD * D, -(it.Y - H / 2) / fD * D, -D);
    f.rotation.set(0, 0, -(it.ang || 0));
    f.scale.setScalar(it.H * D / fD);
    const s = it.s || 1, g = POSE.occGap;
    if (it.o === 'v') {
      ins.occ.position.set(s * 20, 0, g);
      ins.shadow.position.set(-s * 0.09, 0, -0.35); ins.shadow.scale.set(0.18 * -s, 1.6, 1); ins.shadow.rotation.z = 0;
    } else {
      ins.occ.position.set(0, -20, g);
      ins.shadow.position.set(0, 0.07, -0.35); ins.shadow.scale.set(0.14, 1.4, 1); ins.shadow.rotation.z = Math.PI / 2;
    }
    ins.shadow.material.opacity = POSE.shadow;
  }

  function create(canvas) {
    const renderer = new T.WebGLRenderer({ canvas, alpha: true, antialias: true });
    renderer.setClearColor(0x000000, 0);
    const scene = new T.Scene();
    scene.add(new T.HemisphereLight(0xffffff, 0x7a6a5a, 0.9));
    const dl = new T.DirectionalLight(0xffffff, 0.55); dl.position.set(0.6, 1, 1.2); scene.add(dl);
    const cam = new T.PerspectiveCamera(50, 1, 0.05, 100);
    const insts = [makeInstance(scene), makeInstance(scene)];
    let W = 1, H = 1, fD = 500;
    const debug = { skeleton: false, xray: false, cover: false };
    const ray = new T.Raycaster();

    function applyDebug() {
      for (const ins of insts) {
        ins.skel.visible = debug.skeleton && ins.frame.visible;
        ins.occ.material = debug.xray ? OCC_XRAY : debug.cover ? OCC_SHOW : OCC_HIDDEN;
        ins.occ.renderOrder = debug.xray ? 10 : -1;
      }
    }
    return {
      POSE,
      resize(w, h, dpr) { W = w; H = h; renderer.setPixelRatio(dpr || 1); renderer.setSize(w, h, false); },
      setDebug(d) { Object.assign(debug, d); applyDebug(); },
      // list: up to two Pips {X,Y,ang,H,o,s,lean,t,blink,scared,grip}
      render(list, focal) {
        fD = focal;
        cam.fov = 2 * Math.atan(H / 2 / fD) / D2R; cam.aspect = W / H; cam.updateProjectionMatrix();
        insts.forEach((ins, i) => {
          const it = list[i]; ins.it = it || null; ins.frame.visible = !!it;
          if (it) { place(ins, it, W, H, fD); pose(ins, it); }
        });
        applyDebug();
        renderer.render(scene, cam);
      },
      clear() { insts.forEach(i => { i.frame.visible = false; i.it = null; }); applyDebug(); renderer.render(scene, cam); },
      // true if a tap within r px of (x,y) lands on a visible part of Pip #0
      hitTest(x, y, r) {
        const ins = insts[0]; if (!ins.it) return false;
        const objs = [ins.occ]; ins.rig.root.traverse(o => { if (o.isMesh) objs.push(o); });
        const offs = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7]];
        for (const [ox, oy] of offs) {
          ray.setFromCamera({ x: (x + ox * r) / W * 2 - 1, y: -(y + oy * r) / H * 2 + 1 }, cam);
          const hits = ray.intersectObjects(objs, false);
          if (hits.length && hits[0].object.userData.part) return true;
        }
        return false;
      },
      // share of each body part that is NOT behind the cover (0..1), for Pip #0
      visibility() {
        const ins = insts[0], it = ins.it, out = {}; if (!it) return out;
        const v = new T.Vector3(), s = it.s || 1;
        const name = p => p === 'arm' + (s > 0 ? 'Neg' : 'Pos') ? 'armNear' : p === 'hand' + (s > 0 ? 'Neg' : 'Pos') ? 'handNear' : p.startsWith('arm') ? 'armFar' : p.startsWith('hand') ? 'handFar' : p;
        const acc = {};
        for (const key in ins.rig.parts) for (const m of ins.rig.parts[key]) {
          const pos = m.geometry.attributes.position, step = Math.max(1, Math.floor(pos.count / 40));
          const nm = it.o === 'h' ? (key.startsWith('arm') ? 'armNear' : key.startsWith('hand') ? 'handNear' : key) : name(key);
          const a = acc[nm] = acc[nm] || [0, 0];
          for (let i = 0; i < pos.count; i += step) {
            v.fromBufferAttribute(pos, i); m.localToWorld(v); ins.frame.worldToLocal(v);
            const behind = v.z < POSE.occGap && (it.o === 'v' ? v.x * s > 0 : v.y < 0);
            a[1]++; if (!behind) a[0]++;
          }
        }
        for (const k in acc) out[k] = acc[k][0] / acc[k][1];
        return out;
      }
    };
  }

  window.Pip3D = { create, POSE, PARTS };
})();

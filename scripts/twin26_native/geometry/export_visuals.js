// Export only subject meshes, in each simulated link's local coordinates.
// The viewer's playback frame, lights, cameras, felt and HUD are never baked.
async code => {
  pause();
  const roots = new Map(), names = [], textures = [], images = new Map();
  function bind(node, name, unit) {
    roots.set(node, {id: names.length, unit});
    names.push(name);
  }
  if (code === "D05") {
    for (const name of payload.names) bind(parts[name], name, 1);
  } else {
    for (const [j, arm] of arms.entries()) {
      const prefix = code === "D08" ? ["L/", "R/"][j] : ["left_", "right_"][j];
      bind(arm, prefix + "aloha_base_link", 1);
      for (const {g, s} of joints.slice(8*j, 8*j+8))
        bind(g, prefix + s.name.slice(s.name.indexOf("aloha_")), 1);
    }
    for (const [name, node] of Object.entries(props)) {
      if (name === "world") {
        node.children.forEach((mesh, i) => bind(mesh, ["geom:support", "geom:lip"][i], .001));
      } else bind(node, name, .001);
    }
  }

  const buffers = [], batches = new Map();
  function texture(t) {
    if (!t) return -1;
    if (images.has(t.image)) return images.get(t.image);
    const c = document.createElement("canvas");
    c.width = t.image.width;
    c.height = t.image.height;
    const ctx = c.getContext("2d");
    if (t.flipY) { ctx.translate(0,c.height); ctx.scale(1,-1); }
    ctx.drawImage(t.image,0,0);
    const pixels = ctx.getImageData(0,0,c.width,c.height).data;
    const id = textures.length;
    textures.push({width:c.width,height:c.height,repeat:t.wrapS===T.RepeatWrapping});
    buffers.push(pixels);
    images.set(t.image,id);
    return id;
  }
  const P = new T.Vector3(), N = new T.Vector3(), U = new T.Vector2(), C = new T.Color();
  let triangles = 0, colored = 0, meshes = 0;
  function visit(node, model, id) {
    if (node.isMesh) {
      meshes++;
      const geo = node.geometry, a = geo.attributes;
      const normal = new T.Matrix3().getNormalMatrix(model);
      const groups = Array.isArray(node.material) ? geo.groups :
        [{start:0,count:(geo.index || a.position).count}];
      for (const group of groups) {
        const m = group.materialIndex == null ? node.material : node.material[group.materialIndex];
        if (!a.normal || m.transparent || (m.map && !a.uv)) throw Error("Unsupported subject mesh");
        if (m.map) m.map.updateMatrix();
        const key = [texture(m.map),texture(m.normalMap),m.side===T.DoubleSide].join(",");
        if (!batches.has(key)) batches.set(key,{vertices:[],indices:[],count:0});
        const b = batches.get(key);
        const v = new Float32Array(16*group.count), index = new Uint32Array(group.count);
        const remap = new Map();
        for (let i=0; i<group.count; i++) {
          const j = group.start+i, k = geo.index ? geo.index.getX(j) : j;
          if (!remap.has(k)) {
            P.fromBufferAttribute(a.position,k).applyMatrix4(model);
            N.fromBufferAttribute(a.normal,k).applyMatrix3(normal).normalize();
            U.set(0,0);
            if (m.map) U.fromBufferAttribute(a.uv,k).applyMatrix3(m.map.matrix);
            C.copy(m.color);
            if (m.vertexColors) {
              C.r *= a.color.getX(k); C.g *= a.color.getY(k); C.b *= a.color.getZ(k);
              colored++;
            }
            v.set([P.x,P.y,P.z,N.x,N.y,N.z,C.r,C.g,C.b,U.x,U.y,
                   m.roughness,m.metalness,m.normalScale.x,m.normalScale.y,id],16*remap.size);
            remap.set(k,b.count++);
          }
          index[i] = remap.get(k);
        }
        b.vertices.push(v.subarray(0,16*remap.size));
        b.indices.push(index);
        triangles += group.count/3;
      }
    }
    for (const child of node.children) {
      if (roots.has(child)) continue;
      if (child.matrixAutoUpdate) child.updateMatrix();
      visit(child,model.clone().multiply(child.matrix),id);
    }
  }
  for (const [root,{unit,id}] of roots)
    visit(root,new T.Matrix4().makeScale(unit,unit,unit),id);
  const draws = [];
  for (const [key,b] of batches) {
    const [color,normal,double] = key.split(",");
    draws.push({color:+color,normal:+normal,double:double==="true",vertices:b.count,
                indices:b.indices.reduce((sum,x)=>sum+x.length,0)});
    buffers.push(...b.vertices,...b.indices);
  }
  const blob = new Blob(buffers).stream().pipeThrough(new CompressionStream("gzip"));
  window.packed = new Uint8Array(await new Response(blob).arrayBuffer());
  return {code,names,textures,draws,triangles,meshes,colored,size:packed.length};
}

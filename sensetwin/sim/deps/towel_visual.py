"""Thick two-sided cloth with curve or filtered textile detail (tasks §52.8)."""
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade

from sensetwin.sim.deps.towel_pattern import texture, textile_normal


def normal_grid(q):
    dx = np.gradient(q,axis=0)
    dy = np.gradient(q,axis=1)
    n = np.cross(dx,dy)
    return n / np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-12)


def mesh(stage, path, q, faces, uv, material):
    ob=UsdGeom.Mesh.Define(stage,path)
    ob.CreatePointsAttr(q.astype(np.float32))
    ob.CreateFaceVertexCountsAttr([3]*len(faces))
    ob.CreateFaceVertexIndicesAttr(faces.flatten())
    ob.CreateSubdivisionSchemeAttr('none')
    ob.CreateDoubleSidedAttr(False)
    ob.CreateNormalsAttr(np.zeros_like(q))
    ob.SetNormalsInterpolation('vertex')
    UsdGeom.PrimvarsAPI(ob).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(uv)
    UsdShade.MaterialBindingAPI.Apply(ob.GetPrim()).Bind(material)
    return ob


def material(stage,path,image=None,colors=False,normal_map=None):
    m=UsdShade.Material.Define(stage,path)
    s=UsdShade.Shader.Define(stage,path+'/Surface');s.CreateIdAttr('UsdPreviewSurface')
    s.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.96)
    s.CreateInput('specularColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.025))
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
    if image:
        uv=UsdShade.Shader.Define(stage,path+'/UV');uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
        tex=UsdShade.Shader.Define(stage,path+'/Texture');tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str(image.resolve()))
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(),'rgb')
        if normal_map:
            normal=UsdShade.Shader.Define(stage,path+'/Normal');normal.CreateIdAttr('UsdUVTexture')
            normal.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str(normal_map.resolve()))
            normal.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw')
            normal.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2,2,2,1))
            normal.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
            normal.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
            s.CreateInput('normal',Sdf.ValueTypeNames.Normal3f).ConnectToSource(normal.ConnectableAPI(),'rgb')
    elif colors:
        reader=UsdShade.Shader.Define(stage,path+'/Color');reader.CreateIdAttr('UsdPrimvarReader_float3')
        reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('displayColor')
        s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(),'result')
    else:
        s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.46,.014,.01))
    return m


class TowelVisual:
    def __init__(self,stage,cfg,rest,faces,out,root='/World'):
        self.cfg=cfg;self.shape=tuple(cfg['grid']);self.items=[];self.bindings=[]
        self.curved_pile=cfg.get('pile_mode','curves')=='curves'
        nx,ny=self.shape;w,h=cfg['size_m']
        u,v=np.meshgrid(np.linspace(0,1,nx),np.linspace(0,1,ny),indexing='ij')
        uv=np.column_stack((u.ravel(),1-v.ravel())).astype(np.float32)
        spacing=cfg['terry_spacing_m'];rng=np.random.default_rng(cfg['seed'])
        lu,lv=np.meshgrid(np.arange(.005,w-.005,spacing)/w,np.arange(.005,h-.005,spacing)/h,indexing='ij')
        lu=lu.ravel();lv=lv.ravel()
        if not self.curved_pile:lu=lu[:0];lv=lv[:0]
        lu+=rng.uniform(-.35,.35,len(lu))*spacing/w;lv+=rng.uniform(-.35,.35,len(lv))*spacing/h
        self.i=np.floor(lu*(nx-1)).astype(int);self.j=np.floor(lv*(ny-1)).astype(int)
        a=(lu*(nx-1)-self.i)[:,None];b=(lv*(ny-1)-self.j)[:,None]
        self.weights=tuple(t.astype(np.float32) for t in ((1-a)*(1-b),a*(1-b),a*b,(1-a)*b))
        self.angle=rng.uniform(-np.pi,np.pi,len(lu));self.height=rng.uniform(.7,1.2,len(lu))*cfg['terry_height_m']
        self.yarn_width=cfg.get('terry_yarn_width_m',.00038)
        compressed=cfg.get('pile_compression',False) and self.curved_pile
        envelope=cfg['render_thickness_m']+(self.yarn_width if self.curved_pile else 0.)+(0. if compressed else 2*self.height.max(initial=0.))
        if envelope>cfg['collision_thickness_m']:
            raise ValueError('Pile envelope exceeds the simulated layer separation')
        self.clearance=None
        if compressed:
            from sensetwin.sim.deps.towel_pile import PileClearance
            self.clearance=PileClearance(rest,faces,cfg)
        self.angle=self.angle.astype(np.float32);self.height=self.height.astype(np.float32)
        self.lean=rng.uniform(-.24,.24,len(lu)).astype(np.float32)[:,None,None]
        for side,reverse in ((1,False),(-1,True)):
            label='Front' if side==1 else 'Reverse';path,pixels=texture(out,cfg['size_m'],reverse)
            normal_map=None if self.curved_pile else textile_normal(out,cfg['size_m'])
            mat=material(stage,root+'/Looks/'+label,path,normal_map=normal_map)
            surface=mesh(stage,root+'/Towel/'+label,rest,faces if side==1 else faces[:,::-1],uv,mat)
            if not self.curved_pile:
                self.items.append((side,surface,None));continue
            curves=UsdGeom.BasisCurves.Define(stage,root+'/Towel/'+label+'Pile')
            curves.CreateTypeAttr('cubic');curves.CreateBasisAttr('catmullRom');curves.CreateWrapAttr('nonperiodic')
            curves.CreateCurveVertexCountsAttr([9]*len(lu));curves.CreateWidthsAttr([self.yarn_width]);curves.SetWidthsInterpolation('constant')
            colors=pixels[np.clip((lv*pixels.shape[0]).astype(int),0,pixels.shape[0]-1),np.clip((lu*pixels.shape[1]).astype(int),0,pixels.shape[1]-1)]/255.
            colors=np.where(colors<=.04045,colors/12.92,((colors+.055)/1.055)**2.4)
            colors*=rng.uniform(.97,1.025,(len(lu),1))
            curves.CreateDisplayColorPrimvar('uniform').Set(colors.astype(np.float32))
            UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(material(stage,root+'/Looks/'+label+'Pile',colors=True))
            self.items.append((side,surface,curves))
        red=material(stage,root+'/Looks/Binding')
        self.boundary=np.array([i*ny for i in range(nx)]+[(nx-1)*ny+j for j in range(1,ny)]+
                               [i*ny+ny-1 for i in range(nx-2,-1,-1)]+[j for j in range(ny-2,0,-1)])
        count=len(self.boundary);ef=[]
        for k in range(count):
            nxt=(k+1)%count;ef.extend(((k,nxt,count+nxt),(k,count+nxt,count+k)))
        self.edge=mesh(stage,root+'/Towel/Binding',np.zeros((count*2,3)),np.asarray(ef),np.zeros((count*2,2)),red)
        self.update(rest)

    def interp(self,g):
        i,j=self.i,self.j
        return sum(w*q for w,q in zip(self.weights,(g[i,j],g[i+1,j],g[i+1,j+1],g[i,j+1])))

    def update(self,points):
        q=points.reshape(*self.shape,3);n=normal_grid(q);half=self.cfg['render_thickness_m']/2
        center=self.interp(q);normal=self.interp(n)
        bad=np.linalg.norm(normal,axis=1)<1e-8
        normal[bad]=n[self.i[bad],self.j[bad]]
        bad=np.linalg.norm(normal,axis=1)<1e-8;normal[bad]=(0.,0.,1.)
        normal/=np.linalg.norm(normal,axis=1,keepdims=True)
        tangent=self.interp(np.gradient(q,axis=0))
        tangent-=normal*(tangent*normal).sum(1,keepdims=True)
        bad=np.linalg.norm(tangent,axis=1)<1e-8
        axis=np.eye(3)[np.argmin(abs(normal[bad]),axis=1)]
        tangent[bad]=np.cross(normal[bad],axis)
        tangent/=np.linalg.norm(tangent,axis=1,keepdims=True)
        tangent=tangent*np.cos(self.angle[:,None])+np.cross(normal,tangent)*np.sin(self.angle[:,None])
        theta=np.array([0,0,np.pi/6,np.pi/3,np.pi/2,2*np.pi/3,5*np.pi/6,np.pi,np.pi],np.float32)[None,:,None]
        arch=np.sin(theta);across=.00031*np.cos(theta)
        caps=None
        if self.clearance:
            caps=self.clearance.update(points,n.reshape(-1,3)).reshape(*self.shape,2)
            caps=self.interp(caps)
        updates=[]
        for side,surface,curves in self.items:
            p=(q+side*half*n).reshape(-1,3).astype(np.float32)
            norm=(side*n).reshape(-1,3).astype(np.float32)
            height=self.height if caps is None else np.minimum(self.height,caps[:,0 if side==1 else 1])
            loops=center[:,None]+side*normal[:,None]*(half+height[:,None,None]*arch)
            loops+=tangent[:,None]*(across+self.lean*height[:,None,None]*arch)
            loops=loops.reshape(-1,3).astype(np.float32)
            if not self.bindings:
                surface.GetPointsAttr().Set(p);surface.GetNormalsAttr().Set(norm)
                if curves is not None:curves.GetPointsAttr().Set(loops)
            updates.extend(((surface.GetPath().pathString,'points',p),(surface.GetPath().pathString,'normals',norm)))
            if curves is not None:updates.append((curves.GetPath().pathString,'points',loops))
        edgeq=q.reshape(-1,3)[self.boundary];edgen=n.reshape(-1,3)[self.boundary]
        e=np.concatenate((edgeq+half*edgen,edgeq-half*edgen)).astype(np.float32)
        tangent=np.roll(edgeq,-1,axis=0)-np.roll(edgeq,1,axis=0)
        outward=np.cross(tangent,edgen)
        outward/=np.maximum(np.linalg.norm(outward,axis=1,keepdims=True),1e-12)
        en=np.concatenate((outward,outward)).astype(np.float32)
        if not self.bindings:self.edge.GetPointsAttr().Set(e);self.edge.GetNormalsAttr().Set(en)
        updates.extend(((self.edge.GetPath().pathString,'points',e),(self.edge.GetPath().pathString,'normals',en)))
        if self.bindings:
            for binding,(_,_,value) in zip(self.bindings,updates):binding.write([value])
        self.updates=updates

    def bind(self,renderer):
        self.bindings=[renderer.bind_array_attribute([p],name,dtype='float32',shape=(3,)) for p,name,_ in self.updates]
        for binding,(_,_,value) in zip(self.bindings,self.updates):binding.write([value])

    def close(self):
        for b in self.bindings:b.unbind()
        self.bindings=[]

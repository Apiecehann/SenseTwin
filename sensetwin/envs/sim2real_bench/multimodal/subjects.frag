#version 330 core
in vec3 P, N, base;
in vec2 texcoord;
in vec4 material;
uniform sampler2D albedo, detail;
uniform sampler2DShadow shadowMap;
uniform bool textured, mapped;
uniform mat4 light;
uniform vec3 eye;
out vec4 pixel;

vec3 bump(vec3 n) {
    vec3 dp1 = dFdx(P), dp2 = dFdy(P);
    vec2 du1 = dFdx(texcoord), du2 = dFdy(texcoord);
    vec3 t = cross(dp2,n)*du1.x + cross(n,dp1)*du2.x;
    vec3 b = cross(dp2,n)*du1.y + cross(n,dp1)*du2.y;
    float scale = inversesqrt(max(1e-25,max(dot(t,t),dot(b,b))));
    vec3 h = texture(detail,texcoord).xyz*2.-1.;
    h.xy *= material.zw;
    return normalize(n*h.z + scale*(t*h.x+b*h.y));
}

float visibility(vec3 n) {
    vec3 uvz = (light * vec4(P+0.0007*n,1.)).xyz * .5 + .5;
    if(any(lessThan(uvz,vec3(0))) || any(greaterThan(uvz,vec3(1)))) return 1.;
    float sum = 0.;
    for (int y=-1;y<=1;y++)
        for (int x=-1;x<=1;x++)
            sum += texture(shadowMap,uvz + vec3(vec2(x,y)/1536.,-.00018));
    return sum/9.;
}

// GGX specular and diffuse reflection, in linear light.
vec3 brdf(vec3 n, vec3 v, vec3 l, vec3 c) {
    vec3 h = normalize(v+l);
    float nv = max(.001,dot(n,v)), nl = max(0.,dot(n,l)), nh = max(0.,dot(n,h));
    float a2 = pow(max(.16,material.x),4.);
    float d = nh*nh*(a2-1.)+1.;
    float g = .5 / max(.0001,nl*sqrt(nv*nv*(1.-a2)+a2)+nv*sqrt(nl*nl*(1.-a2)+a2));
    vec3 f0 = mix(vec3(.04),c,material.y);
    vec3 f = f0 + (1.-f0)*pow(max(0.,1.-dot(v,h)),5.);
    return ((1.-material.y)*c + f*(a2*g/(d*d))) * nl / 3.14159265;
}

void main(){
    vec3 n = normalize(gl_FrontFacing ? N : -N);
    if(mapped) n = bump(n);
    vec3 c = base;
    if(textured) c *= texture(albedo,texcoord).rgb;
    vec3 v = normalize(eye-P);
    float s = visibility(n);
    vec3 ambient = mix(vec3(.25,.25,.26),vec3(.47,.50,.54),n.z*.5+.5);
    vec3 rgb = c * ambient * (1.-.45*material.y)
        + s * vec3(2.35,2.19,1.94)*brdf(n,v,normalize(vec3(-.11,-.71,1.34)),c)
        + vec3(1.29,1.43,1.7)*brdf(n,v,normalize(vec3(-1.04,.85,.78)),c)
        + vec3(.9,.86,.86)*brdf(n,v,normalize(vec3(.59,.41,.44)),c);
    pixel = vec4(max(vec3(0),1.055*pow(max(rgb,vec3(0)),vec3(1./2.4))-.055),.68+.32*s);
}

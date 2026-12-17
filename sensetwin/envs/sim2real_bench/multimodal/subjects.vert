#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 color;
layout(location=3) in vec2 uv;
layout(location=4) in vec4 finish;
layout(location=5) in float link;
uniform mat4 pose[32];
uniform mat4 projection;
out vec3 P, N, base;
out vec2 texcoord;
out vec4 material;
void main(){
    mat4 T = pose[int(link)];
    P = (T * vec4(position,1)).xyz;
    N = mat3(T) * normal;
    base = color;
    texcoord = uv;
    material = finish;
    gl_Position = projection * vec4(P,1);
}

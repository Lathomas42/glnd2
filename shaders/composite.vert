#version 410 core

layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aTex;

out vec2 vTex;

uniform vec2 uScale;
uniform vec2 uPan;
// Rotation/flip: maps the displayed image's texture coordinates (centered)
// to the source image's.
uniform mat2 uOrient;

void main() {
    vec2 pos = aPos * uScale + uPan;
    gl_Position = vec4(pos, 0.0, 1.0);
    vTex = vec2(0.5) + uOrient * (aTex - vec2(0.5));
}

// Only keep the current scene and its most recent neighbor. Some geometry
// and maps are shared, so release only resources that no other scene uses.
function resources(scene) {
    const result = new Set();
    function texture(value) {
        if (value?.isTexture && !value.isRenderTargetTexture) result.add(value);
    }
    texture(scene.world.background);
    texture(scene.world.environment);
    scene.world.traverse(obj => {
        if (obj.isInstancedMesh) result.add(obj);
        if (obj.geometry) result.add(obj.geometry);
        if (!obj.material) return;
        for (const mat of [obj.material].flat()) {
            result.add(mat);
            Object.values(mat).forEach(texture);
            if (mat.uniforms) Object.values(mat.uniforms).forEach(u => texture(u.value));
        }
    });
    return result;
}

const cache = new Map();
const pending = new Map();
export async function loadScene(item) {
    if (cache.has(item)) {
        const ready = cache.get(item);
        cache.delete(item);
        cache.set(item, ready);
        return ready;
    }
    if (!pending.has(item)) {
        const job = item.load()
            .then(module => module.default())
            .then(scene => {
                if (!scene?.world?.isScene) throw new Error('Expected a Three.js world for ' + item.name);
                cache.set(item, scene);
                return scene;
            })
            .finally(() => pending.delete(item));
        pending.set(item, job);
    }
    return pending.get(item);
}

export function trimScenes(active, requested) {
    for (const [item, scene] of cache) {
        if (cache.size <= 2) break;
        if (item === active || item === requested) continue;
        cache.delete(item);
        const unused = resources(scene);
        for (const other of cache.values()) {
            for (const resource of resources(other)) unused.delete(resource);
        }
        scene.dispose?.();
        for (const resource of unused) resource.dispose();
    }
}

export function makePicker(scenes, select, reducedMotion) {
    const nav = document.getElementById('choices');
    const prev = document.getElementById('prev');
    const next = document.getElementById('next');
    const number = n => String(n).padStart(2, '0');
    document.getElementById('total').textContent = '/ ' + number(scenes.length);
    const buttons = scenes.map((item, i) => {
        const button = document.createElement('button');
        button.dataset.scene = item.id;
        button.setAttribute('aria-label', item.name);
        button.title = i < 9 ? item.name + ' (' + (i + 1) + ')' : item.name;
        const img = new Image();
        img.alt = '';
        img.src = item.preview;
        button.appendChild(img);
        nav.appendChild(button);
        button.onclick = () => select(item);
        return button;
    });
    let index = 0;
    function step(delta) {
        index = (index + delta + scenes.length) % scenes.length;
        select(scenes[index]);
    }
    prev.onclick = () => step(-1);
    next.onclick = () => step(1);
    prev.hidden = next.hidden = scenes.length <= 3;
    nav.parentElement.hidden = scenes.length === 1;

    function show(item) {
        index = scenes.indexOf(item);
        document.getElementById('number').textContent = number(index + 1);
        buttons.forEach((button, i) => button.setAttribute('aria-pressed', i === index));
        buttons[index].scrollIntoView({ block: 'nearest', inline: 'center', behavior: reducedMotion ? 'instant' : 'smooth' });
    }
    function loading(item) {
        buttons.forEach((button, i) => {
            if (scenes[i] === item) button.setAttribute('aria-busy', 'true');
            else button.removeAttribute('aria-busy');
        });
    }
    function shortcut(key) {
        if (/^[1-9]$/.test(key)) buttons[Number(key) - 1]?.click();
        if (key === '[') step(-1);
        if (key === ']') step(1);
    }
    return { show, loading, shortcut };
}

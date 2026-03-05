async function loadExample() {
    try {
        const resp = await fetch('/static/example.json');
        const data = await resp.json();
        document.getElementById('message').value = data.message;
    } catch (e) {
        console.error('error loading example', e);
    }
}
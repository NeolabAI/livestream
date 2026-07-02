var pc = null;

function getSelectedAvatarId() {
    var avatarSelect = document.getElementById('avatar-select');
    if (!avatarSelect) {
        return '';
    }
    return String(avatarSelect.value || '').trim();
}

function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

async function postJsonWithRetry(url, payload, options = {}) {
    const retries = Number.isInteger(options.retries) ? options.retries : 2;
    const delayMs = Number.isInteger(options.delayMs) ? options.delayMs : 700;
    const timeoutMs = Number.isInteger(options.timeoutMs) ? options.timeoutMs : 12000;

    let lastError = null;
    for (let attempt = 0; attempt <= retries; attempt += 1) {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), timeoutMs);
        try {
            const response = await fetch(url, {
                body: JSON.stringify(payload),
                headers: {
                    'Content-Type': 'application/json'
                },
                method: 'POST',
                signal: controller.signal,
            });
            clearTimeout(timer);
            return response;
        } catch (err) {
            clearTimeout(timer);
            lastError = err;
            if (attempt < retries) {
                await sleep(delayMs * (attempt + 1));
            }
        }
    }
    throw lastError || new Error('Unknown network error');
}

function negotiate() {
    pc.addTransceiver('video', { direction: 'recvonly' });
    pc.addTransceiver('audio', { direction: 'recvonly' });
    return pc.createOffer().then((offer) => {
        return pc.setLocalDescription(offer);
    }).then(() => {
        // wait for ICE gathering to complete (max 3s timeout to avoid hanging)
        return new Promise((resolve) => {
            if (pc.iceGatheringState === 'complete') {
                resolve();
            } else {
                var timer = setTimeout(resolve, 3000);
                const checkState = () => {
                    if (pc.iceGatheringState === 'complete') {
                        clearTimeout(timer);
                        pc.removeEventListener('icegatheringstatechange', checkState);
                        resolve();
                    }
                };
                pc.addEventListener('icegatheringstatechange', checkState);
            }
        });
    }).then(async () => {
        var offer = pc.localDescription;
        const avatarId = getSelectedAvatarId();
        // Diagnostic: confirm which avatar is bound to the new session.
        // build_avatar_session reads params['avatar']; empty -> server default.
        console.log('[LiveTalking] /offer avatar =', JSON.stringify(avatarId) || '(empty -> default)');
        const response = await postJsonWithRetry('/offer', {
            avatar: avatarId,
            sdp: offer.sdp,
            type: offer.type,
        }, {
            retries: 2,
            delayMs: 800,
            timeoutMs: 15000,
        });
        if (!response.ok) {
            const bodyText = await response.text().catch(() => '');
            throw new Error('/offer failed: HTTP ' + response.status + ' ' + bodyText);
        }
        return response;
    }).then((response) => {
        return response.json();
    }).then((answer) => {
        document.getElementById('sessionid').value = answer.sessionid
        if (typeof window.onLiveTalkingSessionReady === 'function') {
            window.onLiveTalkingSessionReady(answer.sessionid);
        }
        return pc.setRemoteDescription(answer);
    }).catch((e) => {
        const message = (e && e.message) ? e.message : String(e);
        alert('Start session failed: ' + message);
    });
}

function start() {
    var config = {
        sdpSemantics: 'unified-plan'
    };

    var useStunEl = document.getElementById('use-stun');
    if (useStunEl && useStunEl.checked) {
        config.iceServers = [{ urls: ['stun:stun.l.google.com:19302'] }];
    }

    pc = new RTCPeerConnection(config);

    // connect audio / video
    pc.addEventListener('track', (evt) => {
        if (evt.track.kind == 'video') {
            var v = document.getElementById('video');
            if (v) v.srcObject = evt.streams[0];
        } else {
            var a = document.getElementById('audio');
            if (a) a.srcObject = evt.streams[0];
        }
    });

    var startBtn = document.getElementById('start');
    var stopBtn = document.getElementById('stop');
    if (startBtn) startBtn.style.display = 'none';
    if (stopBtn) stopBtn.style.display = 'inline-block';
    return negotiate();
}

function stop() {
    var sid = document.getElementById('sessionid').value || '';
    if (typeof window.onLiveTalkingSessionStopped === 'function' && sid) {
        window.onLiveTalkingSessionStopped(sid);
    }
    var stopBtn = document.getElementById('stop');
    if (stopBtn) stopBtn.style.display = 'none';

    // close peer connection
    setTimeout(() => {
        pc.close();
    }, 500);
}

window.onunload = function(event) {
    var sid = document.getElementById('sessionid').value || '';
    if (typeof window.onLiveTalkingSessionStopped === 'function' && sid) {
        window.onLiveTalkingSessionStopped(sid);
    }
    setTimeout(() => {
        pc.close();
    }, 500);
};

window.onbeforeunload = function (e) {
    var sid = document.getElementById('sessionid').value || '';
    if (typeof window.onLiveTalkingSessionStopped === 'function' && sid) {
        window.onLiveTalkingSessionStopped(sid);
    }
    setTimeout(() => {
        pc.close();
    }, 500);
    e = e || window.event;
    if (e) {
        e.returnValue = 'Đóng trang';
    }
    return 'Đóng trang';
}

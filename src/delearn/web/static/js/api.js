// Same-origin JSON only. Authentication is an HttpOnly session cookie, never a bundle secret.
window.Api = {
  async request(path, body, key) {
    var headers = {};
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    if (key) headers['Idempotency-Key'] = key;
    var response, data, controller = new AbortController();
    var timeout = setTimeout(function () { controller.abort(); }, 15000);
    try {
      response = await fetch(path, {
        method: body !== undefined ? 'POST' : 'GET',
        headers: headers, credentials: 'same-origin', cache: 'no-store', signal: controller.signal,
        body: body !== undefined ? JSON.stringify(body) : undefined
      });
      data = response.status === 204 ? null : await response.json();
    } catch (_) { throw new Error('Немає зв’язку з сервером. Збережені відповіді не втрачено. Спробуйте ще раз.'); }
    finally { clearTimeout(timeout); }
    if (!response.ok) {
      var error = new Error(data.message || 'Не вдалося виконати запит.');
      error.status = response.status;
      error.code = data.code;
      throw error;
    }
    return { status: response.status, data: data };
  },
  async get(path) { return (await this.request(path)).data; },
  async post(path, body, key) { return (await this.request(path, body === undefined ? {} : body, key)).data; }
};

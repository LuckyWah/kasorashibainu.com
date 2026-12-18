const params = new URLSearchParams(location.search);
const title = document.querySelector("#successTitle"), message = document.querySelector("#successMessage"), orderLabel = document.querySelector("#successOrder");
const apiBase = (window.MERCH_API_BASE || (["localhost", "127.0.0.1", "[::1]"].includes(location.hostname) ? "http://127.0.0.1:8052" : "https://api.kasorashibainu.com")).replace(/\/$/, "");
async function confirmOrder(attempt = 0) {
  try {
    const id = params.get("order_id"), token = params.get("token");
    if (!id || !token) throw new Error("Missing order verification details");
    const response = await fetch(`${apiBase}/api/orders/${encodeURIComponent(id)}?token=${encodeURIComponent(token)}`);
    if (!response.ok) throw new Error("Unable to verify order");
    const order = await response.json();
    orderLabel.textContent = `Order: ${order.orderId}`;
    if (order.paymentStatus === "PAID") {
      title.textContent = "Order placed";
      message.textContent = order.trackingNumber
        ? `Your order shipped with ${order.carrier}. Tracking number: ${order.trackingNumber}. Check your email for shipping details.`
        : "Check your email for your order confirmation. We’ll send another email with tracking information when your order ships.";
    } else if (order.paymentStatus === "PENDING") {
      title.textContent = "We are checking your payment.";
      message.textContent = "Please do not submit another payment. Save this page to check your order later.";
      if (attempt < 10) setTimeout(() => confirmOrder(attempt + 1), 3000);
    } else {
      title.textContent = "Order status";
      message.textContent = `Payment status: ${order.paymentStatus}. Contact support if you need help.`;
    }
  } catch (error) {
    title.textContent = "We could not verify your order.";
    message.textContent = "Please contact support before attempting another payment.";
    orderLabel.textContent = "";
  }
}
confirmOrder();

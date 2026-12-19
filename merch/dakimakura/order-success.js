const params = new URLSearchParams(location.search);
const title = document.querySelector("#successTitle"), message = document.querySelector("#successMessage"), orderLabel = document.querySelector("#successOrder");
const apiBase = (window.MERCH_API_BASE || (["localhost", "127.0.0.1", "[::1]"].includes(location.hostname) ? "http://127.0.0.1:8052" : "https://api.kasorashibainu.com")).replace(/\/$/, "");
const orderCopy = {
  en: {confirmation:"Order confirmation", back:"Return to product", checking:"We’re checking your order", wait:"Please keep this page open.", placed:"Order placed", email:"Check your email for your order confirmation. We’ll send another email with tracking information when your order ships.", order:"Order number", pending:"We’re checking your payment", pendingHelp:"Please do not pay again. Save this page to check your order later.", status:"Order status", statusHelp:"We couldn’t confirm this payment. Contact us if you need help.", failed:"We couldn’t verify your order", failedHelp:"Please contact us before trying to pay again.", shipped:"Shipped with {carrier}. Tracking number: {tracking}. Check your email for shipping details."},
  es: {confirmation:"Confirmación del pedido", back:"Volver al producto", checking:"Estamos comprobando tu pedido", wait:"Deja esta página abierta.", placed:"Pedido realizado", email:"Revisa tu correo para ver la confirmación del pedido. Te enviaremos otro correo con el número de seguimiento cuando lo enviemos.", order:"Número de pedido", pending:"Estamos comprobando tu pago", pendingHelp:"No vuelvas a pagar. Guarda esta página para consultar tu pedido más tarde.", status:"Estado del pedido", statusHelp:"No pudimos confirmar el pago. Ponte en contacto con nosotros si necesitas ayuda.", failed:"No pudimos verificar tu pedido", failedHelp:"Ponte en contacto con nosotros antes de volver a intentar el pago.", shipped:"Tu pedido se ha enviado con {carrier}. Número de seguimiento: {tracking}. Revisa tu correo para ver los detalles del envío."},
  ja: {confirmation:"ご注文の確認", back:"商品ページに戻る", checking:"ご注文を確認しています", wait:"このページを開いたままお待ちください。", placed:"ご注文を承りました", email:"注文確認メールをご確認ください。商品を発送しましたら、追跡番号をメールでお知らせします。", order:"注文番号", pending:"お支払いを確認しています", pendingHelp:"再度お支払いせず、このページを保存して後ほど注文状況をご確認ください。", status:"注文状況", statusHelp:"お支払いを確認できませんでした。お困りの場合はお問い合わせください。", failed:"ご注文を確認できませんでした", failedHelp:"再度お支払いをお試しになる前にお問い合わせください。", shipped:"{carrier}で発送しました。追跡番号：{tracking}。詳しくは発送通知メールをご確認ください。"},
  ko: {confirmation:"주문 확인", back:"상품 페이지로 돌아가기", checking:"주문을 확인하고 있습니다", wait:"이 페이지를 닫지 말고 잠시 기다려 주세요.", placed:"주문이 접수되었습니다", email:"이메일로 발송된 주문 확인서를 확인해 주세요. 상품을 발송하면 배송 조회 정보를 이메일로 보내 드립니다.", order:"주문 번호", pending:"결제를 확인하고 있습니다", pendingHelp:"다시 결제하지 마세요. 이 페이지를 저장해 두면 나중에 주문 상태를 확인할 수 있습니다.", status:"주문 상태", statusHelp:"결제를 확인하지 못했습니다. 도움이 필요하시면 문의해 주세요.", failed:"주문을 확인하지 못했습니다", failedHelp:"다시 결제하기 전에 문의해 주세요.", shipped:"{carrier}(으)로 발송했습니다. 운송장 번호는 {tracking}입니다. 자세한 배송 정보는 이메일을 확인해 주세요."},
  "zh-Hant": {confirmation:"訂單確認", back:"返回商品頁面", checking:"正在確認訂單", wait:"請暫時保留此頁面。", placed:"訂單已成立", email:"請查看訂單確認信。商品出貨後，我們會再寄信通知您物流追蹤資訊。", order:"訂單編號", pending:"正在確認付款", pendingHelp:"請勿重複付款。您可以儲存此頁面，稍後查看訂單狀態。", status:"訂單狀態", statusHelp:"目前無法確認付款。如需協助，請聯絡我們。", failed:"無法確認您的訂單", failedHelp:"請先聯絡我們，再嘗試付款。", shipped:"商品已由 {carrier} 寄出。物流追蹤號碼：{tracking}。配送詳情請查看出貨通知信。"},
  "zh-Hans": {confirmation:"订单确认", back:"返回商品页", checking:"正在确认订单", wait:"请暂时不要关闭此页面。", placed:"下单成功", email:"请查收订单确认邮件。商品发货后，我们会另发邮件告知物流跟踪信息。", order:"订单编号", pending:"正在确认付款", pendingHelp:"请勿重复付款。您可以保存此页面，稍后查看订单状态。", status:"订单状态", statusHelp:"暂时无法确认付款。如需帮助，请联系我们。", failed:"无法确认您的订单", failedHelp:"请先联系我们，再尝试付款。", shipped:"商品已由 {carrier} 发出。物流单号：{tracking}。配送详情请查看发货通知邮件。"}
};
const orderLanguage = preferredMerchLanguage(new Set(Object.keys(orderCopy)));
const words = orderCopy[orderLanguage];
document.documentElement.lang = orderLanguage;
document.title = `${words.confirmation} · Kousuke Daki`;
document.querySelectorAll("[data-order-copy]").forEach(element => element.textContent = words[element.dataset.orderCopy]);
title.textContent = words.checking;
message.textContent = words.wait;
async function confirmOrder(attempt = 0) {
  try {
    const id = params.get("order_id"), token = params.get("token");
    if (!id || !token) throw new Error("Missing order verification details");
    const response = await fetch(`${apiBase}/api/orders/${encodeURIComponent(id)}?token=${encodeURIComponent(token)}`);
    if (!response.ok) throw new Error("Unable to verify order");
    const order = await response.json();
    orderLabel.textContent = `${words.order}: ${order.orderId}`;
    if (order.paymentStatus === "PAID") {
      title.textContent = words.placed;
      message.textContent = order.trackingNumber
        ? words.shipped.replace("{carrier}", () => order.carrier).replace("{tracking}", () => order.trackingNumber)
        : words.email;
    } else if (order.paymentStatus === "PENDING") {
      title.textContent = words.pending;
      message.textContent = words.pendingHelp;
      if (attempt < 10) setTimeout(() => confirmOrder(attempt + 1), 3000);
    } else {
      title.textContent = words.status;
      message.textContent = words.statusHelp;
    }
  } catch (error) {
    title.textContent = words.failed;
    message.textContent = words.failedHelp;
    orderLabel.textContent = "";
  }
}
confirmOrder();
